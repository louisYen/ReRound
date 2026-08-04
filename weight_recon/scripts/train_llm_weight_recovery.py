#!/usr/bin/env python

import json
import random
from pathlib import Path
from datetime import datetime, timedelta
import os.path as osp
import logging
import contextlib

import torch.nn.functional as F

import os, sys

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from rich.console import Console
from rich.table import Table

from typing import Optional, Dict, Any, List, Sequence
from functools import partial

import gc

try:
    from accelerate import Accelerator
    _HAS_ACCELERATE = True
except Exception:
    _HAS_ACCELERATE = False

try:
    import yaml
except ImportError:
    yaml = None

import configargparse
import torch.nn as nn

import time
from deepfloyd_if.modules.stage_II_analog import IFStageII

from miscs.weight_recovery_rendering import (
    save_weight_recovery, _to_01_from_minus1_1, _mean_over_channel_01)
from miscs.normweight_recovery_metrics import (
    NormalizedWeightRecoveryMetricManager,
    log_normalized_weight_metrics_table
)

from peft import LoraConfig, get_peft_model

from dataset_llm_weight_recovery import WeightDataset
from utils.logging_helpers import setup_logger

from collections import defaultdict

console = Console()

# ============================
# Distributed helpers
# ============================
def ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()

def get_world_size() -> int:
    return dist.get_world_size() if ddp_is_initialized() else 1

def get_rank() -> int:
    return dist.get_rank() if ddp_is_initialized() else 0

def is_main_process() -> bool:
    return get_rank() == 0


def ddp_init(backend: str = "nccl", timeout_sec: int = 1800):
    if ddp_is_initialized():
        return
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend=backend,
        timeout=timedelta(seconds=timeout_sec),
        init_method="env://",
    )


def ddp_cleanup():
    if ddp_is_initialized():
        dist.barrier()
        dist.destroy_process_group()


# ============================
# Seed
# ============================
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def print_param_table(
        console: Console,
        model: torch.nn.Module,
        trainable_params: list,
        logger: Optional[logging.Logger] = None):

    def _format_num(n: int) -> str:
        if n >= 1_000_000_000_000:
            return f"{n/1_000_000_000_000:.2f}T"
        if n >= 1_000_000_000:
            return f"{n/1_000_000_000:.2f}B"
        if n >= 1_000_000:
            return f"{n/1_000_000:.2f}M"
        if n >= 1_000:
            return f"{n/1_000:.2f}K"
        return str(n)

    trainable_n = sum(p.numel() for p in trainable_params if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())

    t = Table(title="Parameter Summary", show_lines=False)
    t.add_column("Type", justify="left")
    t.add_column("Count", justify="right")
    t.add_row("🔥 Trainable (ControlNet)", _format_num(trainable_n))
    t.add_row("🧮 Total (whole model)", _format_num(total_n))
    console.print(t)

    if logger is not None:
        logger.info("===== Parameter Summary =====")
        logger.info(f"Trainable (ControlNet): {_format_num(trainable_n)}")
        logger.info(f"Total (whole model): {_format_num(total_n)}")

        ratio = 100 * trainable_n / total_n
        logger.info(f"Trainable ratio: {ratio:.3f}%")


# ============================
# DataLoader
# ============================
def create_dataloader(
    dataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    dist_mode: str,
    eval_mode: bool,
):
    use_dist = dist_mode in {"ddp", "accelerate"}

    shuffle = not bool(eval_mode)
    drop_last = not bool(eval_mode)

    sampler = None
    if use_dist:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        drop_last=drop_last,
        sampler=sampler,
        pin_memory=True,
    )


# ============================
# Params: ControlNet-only trainable
# ============================
def freeze_all_params(model: torch.nn.Module) -> None:
    for _, p in model.named_parameters():
        p.requires_grad = False


# ============================
# Checkpoint
# ============================
def load_checkpoint_strict(model: torch.nn.Module, ckpt_path: str, device: torch.device, dtype: torch.dtype):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_sd = ckpt["model_state_dict"]

    model_sd = model.state_dict()
    ckpt_has_module = all(k.startswith("module.") for k in ckpt_sd.keys())
    model_has_module = all(k.startswith("module.") for k in model_sd.keys())

    if ckpt_has_module and not model_has_module:
        ckpt_sd = {k[len("module."):]: v for k, v in ckpt_sd.items()}
    elif not ckpt_has_module and model_has_module:
        ckpt_sd = {f"module.{k}": v for k, v in ckpt_sd.items()}

    msg = model.load_state_dict(ckpt_sd, strict=True)
    model.to(device=device, dtype=dtype)
    return ckpt, msg


# ============================
# Eval (val/test render only)
# ============================
def evaluate_split(
    *,
    stage_2: IFStageII,
    stage_2_ref: IFStageII,
    args,
    device: torch.device,
    model_dtype: torch.dtype,
    text_prompts: torch.Tensor,
    log_path_base: str,
    step_tag: int,
    split: str,
    get_autocast_cm,
    logger: Optional[logging.Logger] = None,
    rank: int,
    world_size: int,
    src_model_checkpoint: Dict[str, Any] = None,
    src_weight_cfg: Dict[str, Any] = None,
    with_multistage: bool = False,
):

    stage_2.model.eval()
    if stage_2_ref is not None:
        stage_2_ref.model.eval()

    metric_mgr = NormalizedWeightRecoveryMetricManager.create(
        next(stage_2.model.parameters()).device
    )

    test_dataset = WeightDataset(
        src_model_checkpoint=src_model_checkpoint,
        stage=split,
        train_length=args.train_length,
        bit_ladder=[args.lowprec_bit_depth, args.cond_bit_depth, args.target_bit_depth],
        size=args.val_res,
        logger=logger,
        round_mode=args.round_mode,
        **src_weight_cfg,
    )

    recovered_state = {
        layer_name: entry["weight"].clone()
        for layer_name, entry in test_dataset.weight_source.items()
    }

    loader = create_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=int(args.eval_workers),
        seed=int(args.seed),
        dist_mode=args.dist_mode,
        eval_mode=args.eval,
    )

    render_dir = osp.join(
        log_path_base,
        f"{split}",
        f"bits-{args.cond_bit_depth}to{args.target_bit_depth}",
    )
    Path(render_dir).mkdir(parents=True, exist_ok=True)

    bit_ladder = [
        int(args.lowprec_bit_depth),
        int(args.cond_bit_depth),
        int(args.target_bit_depth),
    ]

    if logger is not None and int(rank) == 0:
        logger.info(
            "Progressive inference bit ladder: %s",
            " -> ".join(str(x) for x in bit_ladder),
        )

    max_val = int(args.max_val_imgs or 0)
    processed = 0

    layer_total_patches = defaultdict(int)
    layer_restored_patches = defaultdict(int)

    layer_kernel_total_patches = defaultdict(int)
    layer_kernel_restored_patches = defaultdict(int)

    for meta in test_dataset.sample_index:
        layer_name = meta["layer_name"]
        kh = int(meta["kernel_h_idx"])
        kw = int(meta["kernel_w_idx"])

        layer_total_patches[layer_name] += 1
        layer_kernel_total_patches[(layer_name, kh, kw)] += 1

    total_expected_patches = len(test_dataset.sample_index)

    total_restore_count = 0
    total_restore_numel = 0
    total_restore_abs_sum = 0.0
    total_restore_sq_sum = 0.0
    total_restore_log_limit = 20

    for iteration, sample in enumerate(tqdm(loader, disable=not is_main_process())):
        if max_val > 0 and processed >= max_val:
            break

        with get_autocast_cm():
            conditioning = sample["conditioning"].to(device, non_blocking=True).to(model_dtype)
            sig_start = sample["low_prec"].to(device, non_blocking=True).to(model_dtype)
            target_next_bit = sample["target"].to(device, non_blocking=True).to(model_dtype)

            B, Cch, H, W = conditioning.shape

            if bool(args.force_aux_8):
                pad_ch = (8 - (int(args.aux_channels) % 8)) % 8
                if pad_ch > 0 and Cch % 8 > 0:
                    zeros = torch.zeros(
                        (B, pad_ch, H, W),
                        device=device,
                        dtype=model_dtype,
                    )
                    conditioning = torch.cat((conditioning, zeros), dim=1)

            text_batch = text_prompts[0:1, ...].expand(B, -1, -1).contiguous()

        has_next_bit_target = "target" in sample
        tgt_next_bit_01 = None
        if has_next_bit_target:
            tgt_next_bit_01 = sample["target"].to(
                device, non_blocking=True
            ).to(model_dtype)
            tgt_next_bit_01 = tgt_next_bit_01[:, 0:1, :, :].float().clamp(0, 1)

        stage_render_items: List[dict] = []
        recovery_bit_ladder = bit_ladder[1:]

        if with_multistage:
            assert stage_2_ref is not None, "Forgot to load stage_2_ref"

        for stage_idx, source_bit_depth in enumerate(recovery_bit_ladder[:-1]):

            with get_autocast_cm():
                color_in = sig_start

                if stage_2_ref is not None:
                    sample_out_raw, _ = stage_2_ref.embeddings_to_image(
                        sample_timestep_respacing=str(args.steps),
                        low_res=2 * sig_start - 1,
                        support_noise=2 * sig_start - 1,
                        support_noise_less_qsample_steps=int(args.support_noise_less_qsample_steps),
                        seed=None,
                        t5_embs=text_batch,
                        hint=2 * sig_start - 1,
                        aug_level=float(args.aug_level),
                        sample_loop=str(args.sample_loop),
                        dynamic_thresholding_p=float(args.dynamic_thresholding_p),
                        dynamic_thresholding_c=float(args.dynamic_thresholding_c),
                        return_all_steps=False,
                    )

                    pred_signal = _to_01_from_minus1_1(sample_out_raw)
                    pred_signal = _mean_over_channel_01(pred_signal)

                    conditioning = pred_signal.repeat(1, Cch, 1, 1).to(model_dtype)

                sample_out_raw, _ = stage_2.embeddings_to_image(
                    sample_timestep_respacing=str(args.steps),
                    low_res=2 * color_in - 1,
                    support_noise=2 * color_in - 1,
                    support_noise_less_qsample_steps=int(args.support_noise_less_qsample_steps),
                    seed=None,
                    t5_embs=text_batch,
                    hint=2 * conditioning - 1,
                    aug_level=float(args.aug_level),
                    sample_loop=str(args.sample_loop),
                    dynamic_thresholding_p=float(args.dynamic_thresholding_p),
                    dynamic_thresholding_c=float(args.dynamic_thresholding_c),
                    return_all_steps=bool(args.return_all_steps),
                )

            pred_signal = _to_01_from_minus1_1(sample_out_raw)
            pred_signal = _mean_over_channel_01(pred_signal)

            target_stage_bit_depth = bit_ladder[stage_idx + 2]

            stage_render_items.append(
                {
                    "sample_idx": sample["sample_idx"],
                    "stage_idx": stage_idx,
                    "from_bit": source_bit_depth,
                    "to_bit": target_stage_bit_depth,
                    "input_01": color_in[:, 0:1, :, :].detach(),
                    "pred_01": pred_signal.detach(),
                    "sample_out_raw": sample_out_raw.detach(),

                    "layer_name": sample["layer_name"],
                    "kernel_h_idx": sample["kernel_h_idx"],
                    "kernel_w_idx": sample["kernel_w_idx"],
                    "crop_h0": sample["crop_h0"],
                    "crop_h1": sample["crop_h1"],
                    "crop_w0": sample["crop_w0"],
                    "crop_w1": sample["crop_w1"],
                }
            )

            pred_curr_cont_01 = pred_signal.clone()

        pred_final_01 = pred_curr_cont_01

        if tgt_next_bit_01 is not None:
            metric_mgr.update_from_outputs(
                pred_weight_bchw_01=pred_final_01,
                target_weight_bchw_01=tgt_next_bit_01,
                valid_mask_bchw=sample["valid_mask"],
            )

        restore_count = 0
        restore_numel = 0
        restore_abs_sum = 0.0
        restore_sq_sum = 0.0

        if bool(args.do_recovery):
            for b in range(pred_final_01.shape[0]):
                layer_name = sample["layer_name"][b]
                if not isinstance(layer_name, str):
                    layer_name = str(layer_name)

                kh = int(sample["kernel_h_idx"][b])
                kw = int(sample["kernel_w_idx"][b])

                h0 = int(sample["crop_h0"][b])
                h1 = int(sample["crop_h1"][b])
                w0 = int(sample["crop_w0"][b])
                w1 = int(sample["crop_w1"][b])

                pred_01 = pred_final_01[b, 0].detach().cpu().float().clamp(0.0, 1.0)
                valid_mask = sample["valid_mask"][b, 0].cpu().float()

                norm_scale = sample["norm_scale"][b].cpu().float()
                norm_zero = sample["norm_zero"][b].cpu().float()

                recovered_patch = pred_01 * norm_scale + norm_zero
                recovered_patch = recovered_patch * valid_mask

                hh = h1 - h0
                ww = w1 - w0

                recovered_crop = recovered_patch[:hh, :ww].contiguous()

                if recovered_state[layer_name].dim() == 4:
                    recovered_state[layer_name][h0:h1, w0:w1, kh, kw] = recovered_crop
                    fp_crop = test_dataset.weight_source[layer_name]["weight"][h0:h1, w0:w1, kh, kw]
                else:
                    recovered_state[layer_name][h0:h1, w0:w1] = recovered_crop
                    fp_crop = test_dataset.weight_source[layer_name]["weight"][h0:h1, w0:w1]

                diff = recovered_crop - fp_crop

                restore_count += 1
                restore_numel += diff.numel()
                restore_abs_sum += diff.abs().sum().item()
                restore_sq_sum += diff.pow(2).sum().item()

                total_restore_count += 1
                total_restore_numel += diff.numel()
                total_restore_abs_sum += diff.abs().sum().item()
                total_restore_sq_sum += diff.pow(2).sum().item()

                layer_restored_patches[layer_name] += 1
                layer_kernel_restored_patches[(layer_name, kh, kw)] += 1

                layer_done = layer_restored_patches[layer_name]
                layer_total = layer_total_patches[layer_name]

                kernel_done = layer_kernel_restored_patches[(layer_name, kh, kw)]
                kernel_total = layer_kernel_total_patches[(layer_name, kh, kw)]

                kernel_text = f"k=({kh},{kw})" if kh >= 0 and kw >= 0 else "fc"

                if (
                    logger is not None
                    and int(rank) == 0
                    and total_restore_count <= total_restore_log_limit
                ):
                    logger.info(
                        "[restore] global=[%d/%d] layer=[%d/%d] kernel=[%d/%d] "
                        "sample=%s layer=%s %s crop=[%d:%d,%d:%d] "
                        "pred01=[%.6f, %.6f] norm_zero=[%.6e, %.6e] norm_scale=[%.6e, %.6e] "
                        "recovered=[%.6e, %.6e] fp32=[%.6e, %.6e] "
                        "mae=%.6e mse=%.6e",
                        total_restore_count,
                        total_expected_patches,
                        layer_done,
                        layer_total,
                        kernel_done,
                        kernel_total,
                        int(sample["sample_idx"][b]),
                        layer_name,
                        kernel_text,
                        h0, h1, w0, w1,
                        float(pred_01.min().item()),
                        float(pred_01.max().item()),
                        float(norm_zero.min().item()),
                        float(norm_zero.max().item()),
                        float(norm_scale.min().item()),
                        float(norm_scale.max().item()),
                        float(recovered_crop.min().item()),
                        float(recovered_crop.max().item()),
                        float(fp_crop.min().item()),
                        float(fp_crop.max().item()),
                        float(diff.abs().mean().item()),
                        float(diff.pow(2).mean().item()),
                    )

                if (
                    logger is not None
                    and int(rank) == 0
                    and kernel_done == kernel_total
                ):
                    logger.info(
                        "[restore-kernel-done] layer=%s %s restored=[%d/%d] layer_progress=[%d/%d]",
                        layer_name,
                        kernel_text,
                        kernel_done,
                        kernel_total,
                        layer_done,
                        layer_total,
                    )

                if (
                    logger is not None
                    and int(rank) == 0
                    and layer_done == layer_total
                ):
                    logger.info(
                        "[restore-layer-done] layer=%s restored_patches=[%d/%d]",
                        layer_name,
                        layer_done,
                        layer_total,
                    )

        processed += B

    m = metric_mgr.compute()
    log_normalized_weight_metrics_table(
        logger,
        tag=split,
        epoch=step_tag,
        metrics=m,
    )

    if bool(args.do_recovery) and logger is not None and int(rank) == 0 and total_restore_numel > 0:
        restore_mae = total_restore_abs_sum / total_restore_numel
        restore_mse = total_restore_sq_sum / total_restore_numel

        logger.info(
            "[restore-summary] restored_patches=[%d/%d] restored_values=%d "
            "fp32_space_mae=%.6e fp32_space_mse=%.6e",
            total_restore_count,
            total_expected_patches,
            total_restore_numel,
            restore_mae,
            restore_mse,
        )

        missing_layers = []
        for layer_name, total_n in layer_total_patches.items():
            done_n = layer_restored_patches[layer_name]
            if done_n != total_n:
                missing_layers.append((layer_name, done_n, total_n))

        if len(missing_layers) > 0:
            logger.warning("[restore-summary] Some layers are not fully restored:")
            for layer_name, done_n, total_n in missing_layers[:20]:
                logger.warning(
                    "[restore-missing] layer=%s restored=[%d/%d]",
                    layer_name,
                    done_n,
                    total_n,
                )
        else:
            logger.info("[restore-summary] all layers fully restored.")

        return m, recovered_state

    return m, None

def get_autocast_cm(
    use_accel_mp: bool,
    amp: bool,
    accelerator=None,
    device: torch.device | None = None,
):
    # Always create a NEW context manager each call (Python 3.11 generator CM is single-use)
    if accelerator is not None:
        return accelerator.autocast() if use_accel_mp else contextlib.nullcontext()
    return torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=bool(amp) and (device.type == "cuda"),
    )

def validate_tuning_args(args):
    if args.lora_unet and not args.tune_unet:
        raise ValueError("--lora_unet requires --tune_unet")

    if args.lora_controlnet and not args.tune_controlnet:
        raise ValueError("--lora_controlnet requires --tune_controlnet")

    # if not args.tune_unet and not args.tune_controlnet:
    #     raise ValueError("At least one of --tune_unet or --tune_controlnet must be enabled.")

# --------------------------------------------------
# LoRA target collection
# --------------------------------------------------
def collect_lora_target_modules(
    model,
    use_unet: bool,
    use_controlnet: bool,
) -> List[str]:
    target_modules = []

    for name, module in model.named_modules():
        # -------------------------
        # ControlNet targets
        # -------------------------
        if use_controlnet and name.startswith("control_model."):
            if name.endswith(("qkv", "encoder_kv", "proj_out")):
                target_modules.append(name)

            elif name.endswith("emb_layers.1"):
                target_modules.append(name)

            elif (
                name.startswith("control_model.zero_convs.")
                and name.endswith(".0")
                and isinstance(module, nn.Conv2d)
            ):
                target_modules.append(name)

            continue

        # -------------------------
        # U-Net targets
        # skip control_model subtree
        # -------------------------
        if use_unet:
            if name.startswith("control_model."):
                continue

            if not (
                "input_blocks." in name
                or "middle_block." in name
                or "middle_block_out." in name
                or "output_blocks." in name
            ):
                continue

            if name.endswith(("qkv", "encoder_kv", "proj_out")):
                target_modules.append(name)

            elif name.endswith("emb_layers.1"):
                target_modules.append(name)

    return sorted(set(target_modules))

# --------------------------------------------------
# apply LoRA once to stage_2.model
# --------------------------------------------------
def add_lora_to_stage2_model(
    model,
    use_unet: bool,
    use_controlnet: bool,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    logger: Optional[logging.Logger] = None,
):
    # freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    target_modules = collect_lora_target_modules(
        model,
        use_unet=use_unet,
        use_controlnet=use_controlnet,
    )

    if logger:
        logger.info("\n[LoRA targets - stage_2.model]")
        for n in target_modules:
            logger.info(n)
    else:
        print("\n[LoRA targets - stage_2.model]")
        for n in target_modules:
            print(n)

    if len(target_modules) == 0:
        raise ValueError("No target modules found for LoRA.")

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )

    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model

# --------------------------------------------------
# full-training param collection
# --------------------------------------------------
def collect_trainable_params_controlnet_and_unet(
    model,
    partial_trainable: bool = False,
    tune_unet: bool = False,
    tune_controlnet: bool = False,
):
    trainable_params = []

    # freeze all first
    for p in model.parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        is_controlnet = name.startswith("control_model.")
        is_unet = not is_controlnet

        # full ControlNet tuning
        if is_controlnet and tune_controlnet:
            if "encoder_pooling" in name or "encoder_proj" in name:
                continue
            p.requires_grad = True
            trainable_params.append(p)

        # full U-Net tuning
        elif is_unet and tune_unet:
            p.requires_grad = True
            trainable_params.append(p)

    return trainable_params


def unfreeze_full_training_branches_after_lora(
    model,
    tune_unet: bool,
    lora_unet: bool,
    tune_controlnet: bool,
    lora_controlnet: bool,
):

    """
    After PEFT wrapping, parameter/module names become things like:
    - base_model.model.control_model....
    """
    for name, p in model.named_parameters():
        # is_controlnet = name.startswith("control_model.")
        is_controlnet = "control_model" in name
        is_unet = not is_controlnet

        # full ControlNet training
        if is_controlnet and tune_controlnet and not lora_controlnet:
            if "encoder_pooling" in name or "encoder_proj" in name:
                continue
            p.requires_grad = True

        # full U-Net training
        if is_unet and tune_unet and not lora_unet:
            p.requires_grad = True

def build_stage2(
    model_load_path: str,
    device: torch.device,
    aux_channels: int,
    do_cn: bool,
    use_accel_mp: bool,
):

    stage_2 = IFStageII(
        "IF-II-M-v1.0",
        device=str(device),
        filename=model_load_path,
        model_kwargs={
            "doCN": bool(do_cn),
            "aux_ch": int(aux_channels),
            "attention_resolutions": "32,16",
        },
    )

    if not use_accel_mp:
        stage_2.model.dtype = torch.float32
        stage_2.model.precision = "32"
        for _, p in stage_2.model.named_parameters():
            p.data = p.data.to(stage_2.model.dtype)
        if bool(do_cn) and hasattr(stage_2.model, "control_model"):
            stage_2.model.control_model.dtype = stage_2.model.dtype
            stage_2.model.control_model.precision = stage_2.model.precision

    return stage_2

# ============================
# CLI
# ============================
def build_parser():
    p = configargparse.ArgParser(
        description="LLM weight recovery with diffusion fine-tuning and eval.",
        formatter_class=configargparse.ArgumentDefaultsHelpFormatter,
    )

    p.add("--logdir", required=True, help="Root directory for logs/checkpoints/renders.")
    p.add("--data_manifest_path", type=str, default=None, help="YAML dataset manifest (shards/ + meta/).")

    p.add("--dist_mode", type=str, default="none", choices=("none", "accelerate", "ddp"),
          help="Execution mode: none | accelerate | ddp (torchrun).")
    p.add("--log_level", type=str, default="INFO", help="Logging level.")
    p.add("--seed", type=int, default=42, help="Global RNG seed.")
    p.add("--num_workers", type=int, default=8, help="Training DataLoader workers.")
    p.add("--eval_workers", type=int, default=2, help="Eval DataLoader workers.")
    p.add("--batch_size", type=int, default=8, help="Training batch size.")
    p.add("--num_epochs", type=int, default=10, help="Epoch count.")
    p.add("--lr", type=float, default=2e-5, help="AdamW learning rate.")
    p.add("--print_freq", type=int, default=50, help="Log every N iterations.")
    p.add("--val_every", type=int, default=8000, help="Checkpoint every N iterations.")
    p.add("--amp", action="store_true", help="Enable AMP in none/ddp mode.")
    p.add("--grad_accum", type=int, default=1, help="Accelerate gradient accumulation steps.")

    p.add("--resume", type=str, default=None, help="Load checkpoint weights before training/eval.")
    p.add(
        "--use_prev_model",
        type=str,
        default=None,
        help="Load checkpoint weights from previous stage")
    p.add("--eval", action="store_true", help="Evaluation-only: run val/test then exit.")

    p.add("--steps", default="super27", type=str, help="Inference timestep respacing.")
    p.add("--sample_loop", default="ddpm", type=str, choices=("ddpm", "ddim"), help="Sampling loop algorithm.")
    p.add("--aug_level", default=0.0, type=float, help="Stage-II aug level.")
    p.add("--dynamic_thresholding_p", default=0.95, type=float, help="Dynamic thresholding p.")
    p.add("--dynamic_thresholding_c", default=1.0, type=float, help="Dynamic thresholding c.")
    p.add("--support_noise_less_qsample_steps", default=0, type=int, help="Skip denoising steps at inference.")

    p.add("--model_load_path", default=None, help="Base IF-II weights path (optional).")
    p.add("--doCN", action="store_true", default=False, help="Enable ControlNet module inside IF model.")
    p.add("--aux_channels", type=int, default=7, help="Aux channels for ControlNet conditioning.")
    p.add("--prev_model_aux_channels", type=int, default=3, help="Aux channels for ControlNet conditioning.")
    p.add("--force_aux_8", action="store_true", default=False, help="Pad aux channels to multiple of 8 with zeros.")
    p.add("--partial_trainable", action="store_true", default=False, help="Debug: restrict trainable ControlNet params subset.")
    p.add("--bias_tsteps", action="store_true", default=False, help="Bias training timesteps towards respacing schedule.")

    p.add("--val_res", type=int, default=64, help="Eval resolution.")
    p.add("--max_val_imgs", type=int, default=0, help="Max rendered items per eval split.")

    # p.add("--use_lora", action="store_true", default=False, help="Enable LoRA module inside ControlNet.")
    p.add("--tune_unet", action="store_true", default=False, help="Fine-tune U-Net")
    p.add("--tune_controlnet", action="store_true", default=False, help="Fine-tune ControlNet")
    p.add("--lora_unet", action="store_true", default=False, help="Use LoRA for U-Net")
    p.add("--lora_controlnet", action="store_true", default=False, help="Use LoRA for ControlNet")

    p.add("--with_multistage", action="store_true", default=False, help="Multi-stage")


    # Bit-depth setting
    p.add(
        "--lowprec_bit_depth",
        type=int,
        default=2,
        help="Low-precision weight signal input."
    )
    p.add(
        "--cond_bit_depth",
        type=int,
        default=2,
        help="Conditioning bit-depth."
    )
    p.add(
        "--target_bit_depth",
        type=int,
        default=32,
        help="Target precision. 32 means FP32 / full precision, not W32 quantization."
    )

    p.add("--return_all_steps", action="store_true", help="Return all diffusion steps (for rendering).")
    p.add("--render_all_steps", action="store_true", help="Render every diffusion step in val/test.")
    p.add("--save_step_every", type=int, default=1, help="Save every N diffusion steps when rendering all steps.")

    p.add("--split", type=str, default="test", choices=["train", "val", "test"])

    p.add(
        "--round_mode",
        type=str,
        default="sr",
        choices=["sr", "nr"])
    p.add("--train_length", type=int, default=100_000, help="Number of samples samepled from weights")
    p.add(
        "--do_recovery",
        action="store_true",
        help="If set, save recovered weights.",
    )
    p.add(
        '--weight_source_model_name',
        default='gemma2_2b',
        type=str,
        help='weight source model name',
    )
    p.add(
        "--include_lm_head",
        action="store_true",
        help="Include lm_head.weight in weight recovery.",
    )
    p.add(
        "--trust_remote_code",
        action="store_true",
        help="If set, save recovered weights.",
    )

    return p

def get_torch_dtype(dtype_name: str):
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Invalid torch dtype: {dtype_name}")
    return getattr(torch, dtype_name)

def retrieve_weight_source(
    weight_source_model_name: str,
    torch_dtype: str = "bfloat16",
    device_map: Optional[str] = None,
    trust_remote_code: bool = False,
    include_lm_head: bool = True,
    include_embedding: bool = False,
    keep_dtype: bool = True,
    name_prefix_to_skip: Optional[Sequence[str]] = None,
    name_substrings_to_skip: Optional[Sequence[str]] = None,
    logger=None,
) -> Dict[str, Any]:
    """
    Load a pretrained model and return selected weight tensors as training source.

    Load the selected LLM weight tensors used by my weight recovery dataset.

    Default behavior:
      - keep Linear weights
      - skip embedding table
      - skip non-weight tensors
      - detach + clone tensors to CPU
      - delete model after extraction

    Returns:
      {
        "model_name": str,
        "weights": Dict[str, Tensor],
        "meta": Dict[str, Any],
      }
    """
    from transformers import AutoModelForCausalLM

    dtype = get_torch_dtype(torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        weight_source_model_name,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )

    model.eval()

    if logger:
        logger.info("Model:\n%s", model)
    else:
        print("Model:\n%s", model)

    if name_prefix_to_skip is None:
        name_prefix_to_skip = []

    if name_substrings_to_skip is None:
        name_substrings_to_skip = []

    weights: Dict[str, torch.Tensor] = {}
    meta: Dict[str, Any] = {
        "model_name": weight_source_model_name,
        "torch_dtype": str(dtype),
        "include_lm_head": include_lm_head,
        "include_embedding": include_embedding,
        "num_tensors": 0,
        "num_params": 0,
        "tensor_shapes": {},
    }

    state_dict = model.state_dict()

    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            continue

        # Only use real weights.
        if not name.endswith(".weight"):
            continue

        # I usually skip token embedding because it is much larger than projection weights.
        if not include_embedding and "embed_tokens" in name:
            continue

        # Optional lm_head control.
        if not include_lm_head and name == "lm_head.weight":
            continue

        # Skip normalization weights.
        if "layernorm" in name.lower() or "norm" in name.lower():
            continue

        # Optional prefix skip.
        if any(name.startswith(p) for p in name_prefix_to_skip):
            continue

        # Optional substring skip.
        if any(s in name for s in name_substrings_to_skip):
            continue

        # Keep source name exactly.
        # Important for mapping recovered weights back later.
        w = tensor.detach()

        if keep_dtype:
            w = w.cpu().clone()
        else:
            w = w.float().cpu().clone()

        weights[name] = w

        meta["num_tensors"] += 1
        meta["num_params"] += int(w.numel())
        meta["tensor_shapes"][name] = tuple(w.shape)

    # Explicitly free model memory.
    del state_dict
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": weight_source_model_name,
        "weights": weights,
        "meta": meta,
    }

# ============================
# Main
# ============================
def main():

    start_time = time.time()

    parser = build_parser()
    args = parser.parse_args()

    global logger, console

    set_global_seed(int(args.seed))

    accelerator = None
    use_accel_mp = False

    if args.dist_mode == "accelerate":
        if not _HAS_ACCELERATE:
            raise RuntimeError("accelerate not found. Install it or use --dist_mode none/ddp.")
        accelerator = Accelerator(gradient_accumulation_steps=int(args.grad_accum))
        use_accel_mp = getattr(accelerator, "mixed_precision", "no") != "no"
        device = accelerator.device
        is_main = accelerator.is_main_process
        world_size = accelerator.num_processes
    elif args.dist_mode == "ddp":
        ddp_init()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        is_main = is_main_process()
        world_size = get_world_size()
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        is_main = True
        world_size = 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_name = "eval" if bool(args.eval) else "finetune"
    log_path_base = osp.join(str(args.logdir), run_name)

    Path(log_path_base).mkdir(parents=True, exist_ok=True)

    cfg = {k: {"value": v} for k, v in vars(args).items()}
    if yaml is not None:
        with open(osp.join(log_path_base, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    else:
        with open(osp.join(log_path_base, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

    run_type = "eval" if bool(args.eval) else "train"
    round_name = args.round_mode if run_type == "train" else "nr"

    def short_count(n: int) -> str:
        n = int(n)
        if n >= 1_000_000:
            return f"{n // 1_000_000}M"
        if n >= 1_000:
            return f"{n // 1_000}K"
        return str(n)

    def safe_model_tag(model_name: str) -> str:
        name = Path(model_name).name
        return (
            name.replace("-", "_")
                .replace(".", "p")
                .replace("/", "_")
        )

    model_tag = safe_model_tag(args.weight_source_model_name)
    lm_head_tag = "lmhead" if bool(args.include_lm_head) else "no_lmhead"

    log_name_parts = [
        run_type,
        f"src-{model_tag}",
        lm_head_tag,
        f"res-{args.val_res}",
        f"round-{round_name}",
        f"ntrain-{short_count(args.train_length)}",
        timestamp,
    ]
    log_file = osp.join(log_path_base, f"{'_'.join(log_name_parts)}.log")

    logger = setup_logger(level=args.log_level, log_file=log_file)

    logger.info(f"[run] mode={run_name}, dist_mode={args.dist_mode}, world_size={world_size}, device={device}")
    logger.info(f"[run] log_path_base={log_path_base}")

    # ============================
    # Prompts
    # ============================
    text_prompts = torch.from_numpy(
        np.load("empty_prompt_1_77_4096.npz", allow_pickle=True)["arr"]
    ).to(device).repeat(int(args.batch_size), 1, 1)

    # ============================
    # Model
    # ============================

    # Model to fine-tune for the current recovery setting.
    stage_2 = build_stage2(
        model_load_path=args.model_load_path,
        device=device,
        aux_channels=args.aux_channels,
        do_cn=args.doCN,
        use_accel_mp=use_accel_mp,
    )

    # Optional previous recovery model for multi-stage recovery.
    stage_2_ref = None
    if args.use_prev_model:
        stage_2_ref = build_stage2(
            model_load_path=args.model_load_path,
            device=device,
            # aux_channels=args.aux_channels,
            aux_channels=args.prev_model_aux_channels,
            do_cn=args.doCN,
            use_accel_mp=use_accel_mp,
        )

    model_dtype = next(stage_2.model.parameters()).dtype
    text_prompts = text_prompts.to(device=device, dtype=model_dtype)


    validate_tuning_args(args)
    use_unet_lora = bool(args.tune_unet and args.lora_unet)
    use_controlnet_lora = bool(args.tune_controlnet and args.lora_controlnet)
    use_any_lora = use_unet_lora or use_controlnet_lora

    # ============================
    # Resume
    # ============================

    # if args.eval and args.use_lora and bool(args.doCN) and hasattr(stage_2.model, "control_model"):
    if args.eval and use_any_lora:
        if logger:
            logger.info("[Applying LoRA to ControlNet]")
        else:
            print("[Applying LoRA to ControlNet]")

        stage_2.model = add_lora_to_stage2_model(
            stage_2.model,
            use_unet=use_unet_lora,
            use_controlnet=use_controlnet_lora,
            r=8,
            alpha=16,
            dropout=0.0,
            logger=logger,
        )

        # if one branch should be full-trained instead of LoRA,
        # unfreeze it after PEFT injection
        unfreeze_full_training_branches_after_lora(
            stage_2.model,
            tune_unet=bool(args.tune_unet),
            lora_unet=bool(args.lora_unet),
            tune_controlnet=bool(args.tune_controlnet),
            lora_controlnet=bool(args.lora_controlnet),
        )

        # LoRA already defines trainable params
        # trainable_params = [p for p in stage_2.model.parameters() if p.requires_grad]
        trainable_params = []

    if args.resume:
        ckpt, msg = load_checkpoint_strict(stage_2.model, str(args.resume), device=device, dtype=model_dtype)
        if is_main:
            logger.info(f"ckpt | loaded {args.resume} (epoch={ckpt.get('epoch', 'N/A')}), {msg}")

    if args.use_prev_model:
        ckpt, msg = load_checkpoint_strict(
            stage_2_ref.model,
            str(args.use_prev_model),
            device=device, dtype=model_dtype)
        if is_main:
            logger.info(f"previous model | loaded {args.use_prev_model} (epoch={ckpt.get('epoch', 'N/A')}), {msg}")
        freeze_all_params(stage_2_ref.model)
        stage_2_ref.model.eval()

    # ============================
    # Trainable params
    # ============================
    freeze_all_params(stage_2.model)

    # if not args.eval and args.use_lora and bool(args.doCN) and hasattr(stage_2.model, "control_model"):
    if not args.eval and use_any_lora:
        if logger:
            logger.info("[Applying LoRA to ControlNet]")
        else:
            print("[Applying LoRA to ControlNet]")

        stage_2.model = add_lora_to_stage2_model(
            stage_2.model,
            use_unet=use_unet_lora,
            use_controlnet=use_controlnet_lora,
            r=8,
            alpha=16,
            dropout=0.0,
            logger=logger,
        )

        # if one branch should be full-trained instead of LoRA,
        # unfreeze it after PEFT injection
        unfreeze_full_training_branches_after_lora(
            stage_2.model,
            tune_unet=bool(args.tune_unet),
            lora_unet=bool(args.lora_unet),
            tune_controlnet=bool(args.tune_controlnet),
            lora_controlnet=bool(args.lora_controlnet),
        )

        trainable_params = [p for p in stage_2.model.parameters() if p.requires_grad]
    elif not args.eval:
        trainable_params = collect_trainable_params_controlnet_and_unet(
            stage_2.model,
            partial_trainable=bool(args.partial_trainable),
            tune_unet=bool(args.tune_unet),
            tune_controlnet=bool(args.tune_controlnet),
        )
    else:
        trainable_params = []

    if is_main:
        print_param_table(console, stage_2.model, trainable_params, logger=logger)
        if bool(args.doCN) and len(trainable_params) == 0:
            logger.warning("[params] doCN=True but no trainable ControlNet params were collected.")

    source: dict = retrieve_weight_source(
        weight_source_model_name=args.weight_source_model_name,
        torch_dtype="bfloat16",
        device_map=None,
        include_lm_head=bool(args.include_lm_head),
        include_embedding=False,
        trust_remote_code=args.trust_remote_code,
        logger=logger,
    )

    src_model_checkpoint = source["weights"]

    src_weight_cfg = {
        "group_size": 128,
        "symmetric": False,
        "include_lm_head": bool(args.include_lm_head),
        "include_embedding": False,
    }

    # ============================
    # Eval-only path
    # ============================
    if bool(args.eval):

        def get_dist_info(accelerator=None) -> tuple[int, int]:
            if accelerator is not None:
                return int(accelerator.process_index), int(accelerator.num_processes)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                return int(torch.distributed.get_rank()), int(torch.distributed.get_world_size())
            return 0, 1

        autocast_cm = partial(
            get_autocast_cm,
            use_accel_mp=use_accel_mp,
            amp=args.amp,
            accelerator=accelerator,
            device=device,
        )

        rank, world_size = get_dist_info(accelerator)

        _, recovered_state = evaluate_split(
            stage_2=stage_2,
            stage_2_ref=stage_2_ref,
            args=args,
            device=device,
            model_dtype=model_dtype,
            text_prompts=text_prompts,
            log_path_base=log_path_base,
            step_tag=0,
            split=args.split,
            get_autocast_cm=autocast_cm,
            logger=logger,
            rank=rank,
            world_size=world_size,
            src_model_checkpoint=src_model_checkpoint,
            src_weight_cfg=src_weight_cfg,
            with_multistage=args.with_multistage,
        )

        if is_main and recovered_state is not None:
            save_dir = Path(log_path_base)
            save_dir.mkdir(parents=True, exist_ok=True)

            save_path = save_dir / f"{model_tag}_recovered_state_dict.pt"

            torch.save(recovered_state, save_path)

            logger.info("[eval] saved recovered checkpoint to: %s", str(save_path))

        if args.dist_mode == "ddp":
            ddp_cleanup()
        if is_main:
            logger.info("[eval] done.")
        sys.exit(0)


    # ============================
    # Data
    # ============================
    train_dataset = WeightDataset(
        src_model_checkpoint=src_model_checkpoint,
        stage="train",
        train_length=args.train_length,
        round_mode=args.round_mode,
        bit_ladder=[args.lowprec_bit_depth, args.cond_bit_depth, args.target_bit_depth],
        size=args.val_res,
        logger=logger, # if is_main else None,
        **src_weight_cfg,
    )
    train_loader = create_dataloader(
        train_dataset,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
        dist_mode=str(args.dist_mode),
        eval_mode=False,
    )

    # ============================
    # Optimizer
    # ============================
    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr))
    gd = stage_2.get_diffusion(None)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp))
    total_iterations = 0

    if args.dist_mode == "accelerate":
        stage_2.model, opt, train_loader = accelerator.prepare(stage_2.model, opt, train_loader)
        if is_main:
            logger.info(f"[accelerate] mixed_precision={getattr(accelerator, 'mixed_precision', 'no')}")
    elif args.dist_mode == "ddp":
        stage_2.model = DDP(
            stage_2.model.to(device),
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    else:
        stage_2.model = stage_2.model.to(device)

    # ============================
    # Checkpoint
    # ============================
    def save_checkpoint(epoch: int):
        if args.dist_mode == "ddp":
            dist.barrier()

        if is_main:
            ckpt_name_epoch = f"ckpt-{int(epoch)}.pt"
            ckpt_path_epoch = osp.join(log_path_base, ckpt_name_epoch)

            ckpt_path_latest = osp.join(log_path_base, "ckpt.pt")

            model_to_save = stage_2.model.module if isinstance(stage_2.model, DDP) else stage_2.model

            state_to_save = {
                "epoch": int(epoch),
                "model_state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
            }

            # torch.save(state_to_save, ckpt_path_epoch)   # The backup (e.g., ckpt-1.pt)
            torch.save(state_to_save, ckpt_path_latest)  # The current pointer (ckpt.pt)

            logger.info(f"[ckpt] at epoch-{epoch} saved: {ckpt_path_latest}")

        if args.dist_mode == "ddp":
            dist.barrier()

    # ============================
    # Train loop
    # ============================
    for epoch in range(int(args.num_epochs)):
        if args.dist_mode == "ddp" and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        if is_main:
            logger.info(f"Starting epoch {epoch}")

        stage_2.model.train()
        rolling_loss = 0.0

        for _, sample in enumerate(tqdm(train_loader, disable=not is_main)):
            if accelerator is not None:
                use_amp = getattr(accelerator, "mixed_precision", "no") != "no"
                autocast_cm = accelerator.autocast() if use_amp else contextlib.nullcontext()
            else:
                autocast_cm = (
                    torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(args.amp))
                    if (device.type == "cuda")
                    else contextlib.nullcontext()
                )

            with autocast_cm:
                conditioning = sample["conditioning"].to(device, non_blocking=True).to(model_dtype)
                # color        = sample["color"].to(device, non_blocking=True).to(model_dtype)
                sig_start    = sample["low_prec"].to(device, non_blocking=True).to(model_dtype)
                target       = sample["target"].to(device, non_blocking=True).to(model_dtype)

                B, Cch, H, W = conditioning.shape
                if bool(args.force_aux_8):
                    pad_ch = (8 - (int(args.aux_channels) % 8)) % 8
                    if pad_ch > 0 and Cch % 8 > 0:
                        zeros = torch.zeros((B, pad_ch, H, W), device=device, dtype=model_dtype)
                        conditioning = torch.cat((conditioning, zeros), dim=1)

                color_in = sig_start

                loss_dict = gd.training_losses(
                    stage_2.model,
                    x_start=2 * target - 1,
                    model_kwargs={
                        "text_emb": text_prompts,
                        "low_res": 2 * color_in - 1,
                        "hint": 2 * conditioning - 1,
                        "aug_level": float(args.aug_level),
                    },
                    bias_tsteps=bool(args.bias_tsteps),
                )
                l = loss_dict["loss"].mean()

            total_iterations += 1

            if accelerator is not None:
                accelerator.backward(l)
                opt.step()
                opt.zero_grad(set_to_none=True)
                cur_loss = float(l.detach().cpu().item())
            else:
                scaler.scale(l).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                cur_loss = float(l.detach().cpu().item())

            rolling_loss += cur_loss

            if is_main and (total_iterations % int(args.print_freq) == 0):
                avg = rolling_loss / float(args.print_freq)
                rolling_loss = 0.0
                current_lr = opt.param_groups[0]["lr"]
                logger.info(
                    "epoch {epoch:02d} "
                    "iter {iter:06d} "
                    "loss: {loss:.6f} "
                    "lr: {lr:.4e}".format(
                        epoch=epoch,
                        iter=total_iterations,
                        loss=avg,
                        lr=current_lr,
                    )
                )

            if total_iterations % int(args.val_every) == 0:
                save_checkpoint(epoch)

        save_checkpoint(epoch)

    if args.dist_mode == "ddp":
        ddp_cleanup()

    end_time = time.time()

    # Calculate total seconds elapsed
    elapsed_seconds = end_time - start_time

    hours, remainder = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    logger.info(f"Elapsed time: {int(hours)} hours, {int(minutes)} minutes, and {seconds:.2f} seconds")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        try:
            ddp_cleanup()
        except Exception:
            pass
        sys.exit(130)

