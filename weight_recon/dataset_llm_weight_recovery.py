import math
from typing import Any, Dict, List, Optional, Literal

import numpy as np
import torch
from torch.utils.data import Dataset


def to_3ch(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(0).repeat(3, 1, 1).float()


def pad_2d(x: torch.Tensor, side: int, fill: float = 0.0) -> torch.Tensor:
    out = torch.full((side, side), fill, dtype=torch.float32)
    h, w = x.shape
    out[:h, :w] = x.float()
    return out


def build_crop_starts(length: int, side: int) -> List[int]:
    if length <= side:
        return [0]

    starts = list(range(0, length - side + 1, side))
    last = length - side

    if starts[-1] != last:
        starts.append(last)

    return sorted(set(starts))


class WeightDataset(Dataset):
    def __init__(
        self,
        src_model_checkpoint: Dict[str, Any],
        stage: str = "train",
        size: int = 128,
        seed: int = 50,
        logger=None,
        bit_ladder: Optional[List[int]] = None,
        train_length: int = 100_000,
        round_mode: Literal["sr", "nr"] = "sr",
        group_size: int = 128,
        symmetric: bool = False,
        include_lm_head: bool = True,
        include_embedding: bool = False,
    ):
        super().__init__()

        assert stage in ["train", "val", "test", "inference"]
        assert size in [64, 128]

        if bit_ladder is None:
            bit_ladder = [2, 3, 4]

        bit_ladder = sorted([int(b) for b in bit_ladder])
        assert len(bit_ladder) == 3

        self.src_model_checkpoint = src_model_checkpoint
        self.stage = stage
        self.img_size = int(size)
        self.logger = logger
        self.train_length = int(train_length)

        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.include_lm_head = bool(include_lm_head)
        self.include_embedding = bool(include_embedding)

        self.bit_ladder = bit_ladder
        self.prev_bit, self.curr_bit, self.next_bit = self.bit_ladder

        self.rounding = {
            "sr": "stochastic",
            "nr": "nearest",
        }[round_mode]

        self.rng = np.random.default_rng(None if stage == "train" else seed)

        self.weight_source = self.build_weight_source()

        if self.stage == "train":
            self.sample_index = None
        else:
            self.sample_index = self.build_sample_index()

        if self.logger is not None:
            self.logger.info(f"[dataset] stage: {self.stage}")
            self.logger.info(f"[dataset] image size: {self.img_size}")
            self.logger.info(f"[dataset] bit ladder: {self.bit_ladder}")
            self.logger.info(f"[dataset] rounding: {self.rounding}")
            self.logger.info(f"[dataset] group size: {self.group_size}")
            self.logger.info(f"[dataset] symmetric: {self.symmetric}")
            self.logger.info(f"[dataset] include lm_head: {self.include_lm_head}")
            self.logger.info(f"[dataset] include embedding: {self.include_embedding}")
            self.logger.info(f"[dataset] weight tensors: {len(self.weight_source)}")
            if self.sample_index is not None:
                self.logger.info(f"[dataset] patches: {len(self.sample_index)}")

    def use_weight(self, name: str, tensor: torch.Tensor) -> bool:
        if not torch.is_tensor(tensor):
            return False

        if not name.endswith(".weight"):
            return False

        if tensor.dim() not in [2, 4]:
            return False

        name_l = name.lower()

        if "norm" in name_l or "layernorm" in name_l or "rmsnorm" in name_l:
            return False

        if "embed_tokens" in name_l and not self.include_embedding:
            return False

        if name == "lm_head.weight" and not self.include_lm_head:
            return False

        return True

    def build_weight_source(self) -> Dict[str, Dict[str, Any]]:
        weight_source = {}

        for name, tensor in self.src_model_checkpoint.items():
            if not self.use_weight(name, tensor):
                continue

            weight = tensor.detach().float().cpu()

            entry = {
                "layer_name": name,
                "weight": weight,
                "shape": tuple(weight.shape),
                "dim": int(weight.dim()),
                "cache": {},
            }

            if weight.dim() == 2:
                entry["cache"][(-1, -1)] = self.prepare_weight_2d(weight)

            weight_source[name] = entry

        return weight_source

    def prepare_weight_2d(self, weight_2d: torch.Tensor) -> Dict[str, Any]:
        weight_2d = weight_2d.float().cpu()
        H, W = weight_2d.shape

        num_groups = math.ceil(W / self.group_size)
        padded_W = num_groups * self.group_size
        pad_W = padded_W - W

        if pad_W > 0:
            pad = weight_2d[:, -1:].expand(H, pad_W)
            weight_pad = torch.cat([weight_2d, pad], dim=1)
        else:
            weight_pad = weight_2d

        weight_group = weight_pad.view(H, num_groups, self.group_size)

        group_min = weight_group.amin(dim=-1)
        group_max = weight_group.amax(dim=-1)

        norm_zero_group = group_min.contiguous()
        norm_scale_group = (group_max - group_min).clamp_min(1e-8).contiguous()

        bits = {}

        for bit in sorted(set(self.bit_ladder)):
            n_levels = 1 << bit
            qmin = 0
            qmax = n_levels - 1

            if self.symmetric:
                max_abs = weight_group.abs().amax(dim=-1).clamp_min(1e-8)
                delta_group = max_abs / ((qmax - qmin) / 2.0)
                zero_point_group = torch.full_like(delta_group, (qmax + qmin) / 2.0)
            else:
                delta_group = ((group_max - group_min) / float(qmax - qmin)).clamp_min(1e-8)
                zero_point_group = torch.round(qmin - group_min / delta_group).clamp(qmin, qmax)

            bits[int(bit)] = {
                "delta_group": delta_group.contiguous(),
                "zero_point_group": zero_point_group.contiguous(),
                "n_levels": int(n_levels),
            }

        return {
            "weight": weight_2d,
            "H": int(H),
            "W": int(W),
            "num_groups": int(num_groups),
            "norm_zero_group": norm_zero_group,
            "norm_scale_group": norm_scale_group,
            "bits": bits,
        }

    def get_pack(self, entry: Dict[str, Any], kh: int, kw: int) -> Dict[str, Any]:
        if entry["dim"] == 2:
            return entry["cache"][(-1, -1)]

        key = (int(kh), int(kw))

        if key not in entry["cache"]:
            weight_2d = entry["weight"][:, :, kh, kw].contiguous()
            entry["cache"][key] = self.prepare_weight_2d(weight_2d)

        return entry["cache"][key]

    def crop_group_param(
        self,
        group_param: torch.Tensor,
        h0: int,
        h1: int,
        w0: int,
        w1: int,
    ) -> torch.Tensor:
        g0 = w0 // self.group_size
        g1 = (w1 - 1) // self.group_size + 1

        param_g = group_param[h0:h1, g0:g1]
        param_full = param_g.repeat_interleave(self.group_size, dim=1)

        start = w0 - g0 * self.group_size
        width = w1 - w0

        return param_full[:, start:start + width].contiguous()

    def quantize_crop_to_01(
        self,
        weight_crop: torch.Tensor,
        delta_crop: torch.Tensor,
        zero_point_crop: torch.Tensor,
        n_levels: int,
        rounding: Literal["nearest", "stochastic"],
    ) -> torch.Tensor:
        q_scaled = weight_crop / delta_crop

        if rounding == "nearest":
            q_int = torch.round(q_scaled)
        elif rounding == "stochastic":
            q_floor = torch.floor(q_scaled)
            prob_up = torch.clamp(q_scaled - q_floor, 0.0, 1.0)
            q_int = q_floor + torch.bernoulli(prob_up)
        else:
            raise ValueError(f"Unknown rounding: {rounding}")

        q_code = torch.clamp(q_int + zero_point_crop, 0, n_levels - 1)
        q_01 = q_code / float(n_levels - 1)

        return q_01.float()

    def build_sample_index(self) -> List[Dict[str, Any]]:
        sample_index = []
        side = self.img_size

        for layer_name, entry in self.weight_source.items():
            weight = entry["weight"]

            if weight.dim() == 2:
                H, W = weight.shape

                h_starts = build_crop_starts(H, side)
                w_starts = build_crop_starts(W, side)

                for h0 in h_starts:
                    for w0 in w_starts:
                        sample_index.append({
                            "layer_name": layer_name,
                            "kernel_h_idx": -1,
                            "kernel_w_idx": -1,
                            "crop_h0": h0,
                            "crop_h1": min(h0 + side, H),
                            "crop_w0": w0,
                            "crop_w1": min(w0 + side, W),
                        })

            else:
                H, W, KH, KW = weight.shape

                h_starts = build_crop_starts(H, side)
                w_starts = build_crop_starts(W, side)

                for kh in range(KH):
                    for kw in range(KW):
                        for h0 in h_starts:
                            for w0 in w_starts:
                                sample_index.append({
                                    "layer_name": layer_name,
                                    "kernel_h_idx": kh,
                                    "kernel_w_idx": kw,
                                    "crop_h0": h0,
                                    "crop_h1": min(h0 + side, H),
                                    "crop_w0": w0,
                                    "crop_w1": min(w0 + side, W),
                                })

        return sample_index

    def sample_train_patch(self) -> Dict[str, Any]:
        side = self.img_size

        layer_names = list(self.weight_source.keys())
        layer_name = layer_names[int(self.rng.integers(0, len(layer_names)))]

        entry = self.weight_source[layer_name]
        weight = entry["weight"]

        if weight.dim() == 2:
            kh = -1
            kw = -1
            H, W = weight.shape
        else:
            H, W, KH, KW = weight.shape
            kh = int(self.rng.integers(0, KH))
            kw = int(self.rng.integers(0, KW))

        h0 = int(self.rng.integers(0, max(H - side + 1, 1)))
        w0 = int(self.rng.integers(0, max(W - side + 1, 1)))

        return {
            "layer_name": layer_name,
            "kernel_h_idx": kh,
            "kernel_w_idx": kw,
            "crop_h0": h0,
            "crop_h1": min(h0 + side, H),
            "crop_w0": w0,
            "crop_w1": min(w0 + side, W),
        }

    def __len__(self) -> int:
        if self.stage == "train":
            return self.train_length
        return len(self.sample_index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        side = self.img_size

        if self.stage == "train":
            meta = self.sample_train_patch()
        else:
            meta = self.sample_index[idx]

        layer_name = meta["layer_name"]
        kh = int(meta["kernel_h_idx"])
        kw = int(meta["kernel_w_idx"])

        h0 = int(meta["crop_h0"])
        h1 = int(meta["crop_h1"])
        w0 = int(meta["crop_w0"])
        w1 = int(meta["crop_w1"])

        entry = self.weight_source[layer_name]
        pack = self.get_pack(entry, kh, kw)

        weight_crop = pack["weight"][h0:h1, w0:w1].contiguous()

        norm_zero_crop = self.crop_group_param(
            pack["norm_zero_group"],
            h0,
            h1,
            w0,
            w1,
        )

        norm_scale_crop = self.crop_group_param(
            pack["norm_scale_group"],
            h0,
            h1,
            w0,
            w1,
        )

        target_crop = ((weight_crop - norm_zero_crop) / norm_scale_crop).clamp(0.0, 1.0)

        rounding = self.rounding if self.stage == "train" else "nearest"

        prev_q = pack["bits"][self.prev_bit]
        curr_q = pack["bits"][self.curr_bit]

        prev_delta_crop = self.crop_group_param(
            prev_q["delta_group"],
            h0,
            h1,
            w0,
            w1,
        )

        prev_zp_crop = self.crop_group_param(
            prev_q["zero_point_group"],
            h0,
            h1,
            w0,
            w1,
        )

        curr_delta_crop = self.crop_group_param(
            curr_q["delta_group"],
            h0,
            h1,
            w0,
            w1,
        )

        curr_zp_crop = self.crop_group_param(
            curr_q["zero_point_group"],
            h0,
            h1,
            w0,
            w1,
        )

        prev_crop = self.quantize_crop_to_01(
            weight_crop=weight_crop,
            delta_crop=prev_delta_crop,
            zero_point_crop=prev_zp_crop,
            n_levels=prev_q["n_levels"],
            rounding=rounding,
        )

        curr_crop = self.quantize_crop_to_01(
            weight_crop=weight_crop,
            delta_crop=curr_delta_crop,
            zero_point_crop=curr_zp_crop,
            n_levels=curr_q["n_levels"],
            rounding=rounding,
        )

        hh = h1 - h0
        ww = w1 - w0

        valid_mask = torch.zeros(side, side, dtype=torch.float32)
        valid_mask[:hh, :ww] = 1.0

        target = pad_2d(target_crop, side) * valid_mask
        x_prev = pad_2d(prev_crop, side) * valid_mask
        x_curr = pad_2d(curr_crop, side) * valid_mask

        norm_scale = pad_2d(norm_scale_crop, side, fill=1.0)
        norm_zero = pad_2d(norm_zero_crop, side, fill=0.0)

        if self.stage == "train" and self.rng.random() > 0.5:
            target = torch.flip(target, dims=[1])
            x_prev = torch.flip(x_prev, dims=[1])
            x_curr = torch.flip(x_curr, dims=[1])
            valid_mask = torch.flip(valid_mask, dims=[1])
            norm_scale = torch.flip(norm_scale, dims=[1])
            norm_zero = torch.flip(norm_zero, dims=[1])

        return {
            "target": to_3ch(target),
            "low_prec": to_3ch(x_prev),
            "conditioning": to_3ch(x_curr),

            "valid_mask": valid_mask.unsqueeze(0),

            "norm_scale": norm_scale,
            "norm_zero": norm_zero,

            "layer_name": layer_name,
            "kernel_h_idx": torch.tensor(kh, dtype=torch.int64),
            "kernel_w_idx": torch.tensor(kw, dtype=torch.int64),

            "crop_h0": torch.tensor(h0, dtype=torch.int64),
            "crop_h1": torch.tensor(h1, dtype=torch.int64),
            "crop_w0": torch.tensor(w0, dtype=torch.int64),
            "crop_w1": torch.tensor(w1, dtype=torch.int64),

            "prev_bit": torch.tensor(self.prev_bit, dtype=torch.int64),
            "curr_bit": torch.tensor(self.curr_bit, dtype=torch.int64),
            "next_bit": torch.tensor(self.next_bit, dtype=torch.int64),

            "sample_idx": torch.tensor(idx, dtype=torch.int64),
        }
