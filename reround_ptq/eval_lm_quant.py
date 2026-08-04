import argparse
import json
import logging
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_quant.quantizer import apply_quantization

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table

try:
    from llm_quant.utils import (
        snapshot_linear_weights,
        audit_quantized_layers,
        audit_weight_changes,
    )
except Exception:
    def snapshot_linear_weights(model):
        return {name: module.weight.detach().clone() for name, module in model.named_modules() if hasattr(module, "weight") and module.weight is not None and module.weight.ndim == 2}

    def audit_quantized_layers(model, logger=None):
        count = sum(1 for _, module in model.named_modules() if getattr(module, "_weight_quantized", False))
        if logger is not None:
            logger.info("Audit quantized layers | count=%d", count)

    def audit_weight_changes(model, before, logger=None, atol=0.0):
        changed = 0
        checked = 0
        for name, module in model.named_modules():
            if name in before and hasattr(module, "weight") and module.weight is not None:
                checked += 1
                if not torch.allclose(before[name].to(module.weight.device), module.weight.detach(), atol=atol, rtol=0.0):
                    changed += 1
        if logger is not None:
            logger.info("Audit weight changes | checked=%d changed=%d", checked, changed)

MODEL_NAME_MAP = {
    "google/gemma-2-2b": "gemma2_2b",
    "google/gemma-3-1b-pt": "gemma3_1b",
    "allenai/OLMo-2-0425-1B": "olmo2_1b",
    "HuggingFaceTB/SmolLM2-1.7B": "smollm2_1p7b",
    "Qwen/Qwen3-1.7B": "qwen3_1p7b",
}



def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("lmeval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def make_serializable(obj):

    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, torch.dtype):
        return str(obj)

    if torch.is_tensor(obj):
        if obj.numel() == 1:
            return obj.item()
        return obj.detach().cpu().tolist()

    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    if isinstance(obj, dict):
        return {str(k): make_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [make_serializable(x) for x in obj]

    return str(obj)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(obj: Any, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(make_serializable(obj), f, sort_keys=False)


def save_json(obj: Any, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(make_serializable(obj), f, indent=2)


def short_model_name(base_model: str) -> str:
    base = base_model.rstrip("/").split("/")[-1]
    return MODEL_NAME_MAP.get(
        base_model,
        MODEL_NAME_MAP.get(base, base.replace("-", "_")),
    )


def precision_tag(bits: Optional[int]) -> str:
    return "fp" if bits is None else f"w{bits}"


def resolve_tasks(task_arg: str, cfg: Dict[str, Any]) -> List[str]:
    task_arg = task_arg.strip()

    if task_arg in cfg.get("groups", {}):
        return cfg["groups"][task_arg]

    if task_arg == "all":
        return cfg["groups"]["all"]

    tasks = [x.strip() for x in task_arg.split(",") if x.strip()]

    for task in tasks:
        if task not in cfg["tasks"]:
            raise ValueError(
                f"Unknown task/group: {task}. "
                f"Available tasks: {list(cfg['tasks'].keys())}. "
                f"Available groups: {list(cfg.get('groups', {}).keys())}."
            )

    return tasks



def get_package_version(package_name: str) -> Optional[str]:
    try:
        import importlib.metadata

        return importlib.metadata.version(package_name)
    except Exception:
        return None


def collect_env_info() -> Dict[str, Any]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": str(sys.version).replace("\n", " "),
        "torch": str(torch.__version__),
        "transformers": str(get_package_version("transformers")),
        "datasets": str(get_package_version("datasets")),
        "lm_eval": str(get_package_version("lm_eval")),
    }


def get_torch_dtype(dtype_name: str):
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Invalid torch dtype: {dtype_name}")
    return getattr(torch, dtype_name)


def load_model_and_tokenizer(args, logger: logging.Logger):
    is_quantized = args.bits is not None

    logger.info(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
    )

    logger.info(f"Loading base model: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=get_torch_dtype(args.dtype),
        device_map=None,
        trust_remote_code=args.trust_remote_code,
    )

    if is_quantized:
        logger.info("Applying quantization | W%s | A=%s", args.bits, args.activation_bits if args.activation_bits is not None else "off")
        logger.info("Quant state: %s", args.quant_state)

        # Snapshot is only for debug. It is not used in evaluation.
        linear_weight_snapshot = snapshot_linear_weights(model)

        model = apply_quantization(
            model=model,
            tokenizer=tokenizer,
            base_model_path=args.base_model,
            bits=args.bits,
            quant_state=args.quant_state,
            args=args,
            logger=logger,
        )

        audit_quantized_layers(model, logger=logger)
        audit_weight_changes(model=model, before=linear_weight_snapshot, logger=logger, atol=0.0)
    else:
        logger.info("Full precision evaluation: no quantization is applied.")

    model.eval()
    model.to(args.device)

    return model, tokenizer


def get_metric_value(
    task_result: Dict[str, Any],
    primary_metric: str,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:

    if primary_metric in task_result:
        return (
            task_result[primary_metric],
            task_result.get(primary_metric + "_stderr", None),
            primary_metric,
        )

    for key, value in task_result.items():
        if key.endswith("_stderr"):
            continue

        if key == primary_metric or key.startswith(primary_metric + ","):
            return value, task_result.get(key + "_stderr", None), key

    for key, value in task_result.items():
        if key.endswith("_stderr"):
            continue

        if primary_metric in key:
            return value, task_result.get(key + "_stderr", None), key

    return None, None, None


def save_lmeval_table(
    results: Dict[str, Any],
    path: Path,
    logger: Optional[logging.Logger] = None,
) -> Optional[str]:
    try:
        table_text = make_table(results)

        with open(path, "w") as f:
            f.write(table_text)
            f.write("\n")

        if logger is not None:
            logger.info("\n" + table_text)

        return table_text

    except Exception as e:
        if logger is not None:
            logger.warning(f"Could not create lm-eval table at {path}: {e}")
        return None


def parse_args():
    parser = argparse.ArgumentParser(
        description="General lm-eval runner for Gemma 2 full precision and in-memory quantized evaluation."
    )

    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=str, default="auto")

    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Torch dtype for loading the base model, e.g., bfloat16, float16, float32.",
    )

    parser.add_argument(
        "--task_config",
        type=str,
        default="configs/eval_tasks.yaml",
    )

    parser.add_argument(
        "--reround_config",
        type=str,
        default=None,
        help="Optional ReRound config YAML, e.g., configs/reround.yaml.",
    )

    parser.add_argument(
        "--model_key",
        type=str,
        default=None,
        help="Model key inside --reround_config, e.g., gemma2_2b.",
    )

    parser.add_argument(
        "--tasks",
        type=str,
        default="quick",
        help="One task, comma-separated tasks, or group name: quick/core/math/code/all.",
    )

    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--logs_dir", type=str, default="logs")
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Debug only. Limit number of examples per task.",
    )

    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip a task if its raw result file already exists.",
    )

    # Seeds for reproducibility
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--numpy_seed", type=int, default=1234)
    parser.add_argument("--torch_seed", type=int, default=1234)
    parser.add_argument("--fewshot_seed", type=int, default=1234)
    parser.add_argument(
        "--quant_seed",
        type=int,
        default=1234,
        help="Seed used only for stochastic rounding / quantization. "
             "If None, use torch_seed.",
    )

    # Quantization variables
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Quantization bits. If omitted, run full precision.",
    )

    parser.add_argument(
        "--quant_state",
        type=str,
        default=None,
        help="Small quantization state path. Do not save/load full duplicated model.",
    )

    parser.add_argument(
        "--quant_method",
        type=str,
        default="uniform",
        choices=["uniform", "stochastic", "recovered"],
        help="Weight rounding method.",
    )

    parser.add_argument(
        "--scale_granularity",
        type=str,
        default="group",
        choices=["tensor", "channel", "group"],
        help="How to compute weight quantization scale/zero-point.",
    )

    parser.add_argument(
        "--group_size",
        type=int,
        default=128,
        help="Group size for group-wise quantization.",
    )

    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="Use symmetric quantization. Default is asymmetric if not set.",
    )

    parser.add_argument(
        "--clip_percentile",
        type=float,
        default=None,
        help="Optional weight clipping percentile, e.g. 99.9. If None, use min/max.",
    )

    parser.add_argument(
        "--ignore_layers",
        type=str,
        default=None,
        help="Comma-separated substrings of layer names to skip.",
    )

    parser.add_argument(
        "--quantize_lm_head",
        action="store_true",
        help="Also quantize lm_head. Default skips lm_head.",
    )

    parser.add_argument(
        "--activation_bits",
        type=int,
        default=None,
        help="Optional activation bits. If omitted, activation quantization is off.",
    )

    parser.add_argument(
        "--activation_scale_method",
        type=str,
        default="token",
        choices=["tensor", "token"],
        help="Activation scale method. token means per token over hidden dimension.",
    )

    parser.add_argument(
        "--activation_symmetric",
        action="store_true",
        help="Use symmetric activation quantization. Default is asymmetric.",
    )

    parser.add_argument(
        "--activation_clip_percentile",
        type=float,
        default=None,
        help="Optional activation clipping percentile. If None, use min/max.",
    )

    parser.add_argument(
        "--activation_quant",
        type=str,
        default=None,
        help=(
            "Activation quant config. Examples: "
            "'off', "
            "'method=dynamic_int8,scale=token,symmetric=true', "
            "'method=hadamard_int8,scale=token,symmetric=true,block=128', "
            "'method=outlier_int8,scale=token,symmetric=true,threshold=6.0'"
        ),
    )

    parser.add_argument(
        "--recovered_state",
        type=str,
        default=None,
        help="Path to recovered full weights. Required for --quant_method recovered.",
    )

    parser.add_argument(
        "--recovered_tau",
        type=float,
        default=None,
        help="Optional recovered-weight trust threshold in quantization-step units.",
    )

    parser.add_argument(
        "--recovered_tau_lmhead",
        type=float,
        default=None,
        help=(
            "Optional lm_head-specific recovered-weight trust threshold. "
            "If not set, lm_head is selected from recovered_tau_candidates."
        ),
    )

    parser.add_argument(
        "--recovered_tau_candidates",
        type=float,
        nargs="+",
        default=None,
        help="Candidate recovered-weight trust thresholds in quantization-step units.",
    )

    parser.add_argument(
        "--rounding_delta",
        type=float,
        default=None,
        help=(
            "Half-width of the uncertain rounding region around 0.5. "
            "For example, delta=0.10 covers fractional values in [0.40, 0.60]."
        ),
    )

    parser.add_argument(
        "--backend",
        type=str,
        default="torch",
        choices=["torch", "gemlite"],
        help="Linear backend after PTQ. gemlite is optional and requires gemlite installed.",
    )

    parser.add_argument(
        "--gaussian_beta",
        "--recovered_beta",
        dest="recovered_beta",
        type=float,
        default=8.0,
        help="Beta for the Gaussian-like decay outside the uncertain rounding region.",
    )

    return parser.parse_args()


def _cli_provided_names(argv: List[str]) -> set:
    names = set()
    for item in argv:
        if not item.startswith("--"):
            continue
        name = item[2:].split("=", 1)[0].replace("-", "_")
        aliases = {
            "gaussian_beta": "recovered_beta",
            "recovered_beta": "recovered_beta",
        }
        names.add(aliases.get(name, name))
    return names


def _format_yaml_list(values: Any) -> str:
    if values is None:
        return ""
    if isinstance(values, (list, tuple)):
        return ",".join(str(x) for x in values)
    return str(values)


def apply_reround_yaml(args):
    """
    Load configs/reround.yaml when requested.

    CLI values still win. The YAML only fills values that were not passed on
    the command line.
    """
    if args.reround_config is None:
        if args.base_model is None:
            raise ValueError("--base_model is required when --reround_config is not used.")
        return args

    if args.model_key is None:
        raise ValueError("--model_key is required when --reround_config is used.")

    with open(args.reround_config, "r") as f:
        obj = yaml.safe_load(f)

    default_cfg = dict(obj.get("default", {}))
    model_cfgs = obj.get("models", {})

    if args.model_key not in model_cfgs:
        raise ValueError(
            f"model_key={args.model_key} not found in {args.reround_config}. "
            f"Available: {list(model_cfgs.keys())}"
        )

    cfg = dict(default_cfg)
    cfg.update(dict(model_cfgs[args.model_key]))

    provided = _cli_provided_names(sys.argv[1:])

    def set_from_config(name: str, value: Any) -> None:
        if value is None or name in provided:
            return
        setattr(args, name, value)

    set_from_config("base_model", cfg.get("base_model"))
    set_from_config("quant_method", cfg.get("quant_method"))
    set_from_config("scale_granularity", cfg.get("scale_granularity"))
    set_from_config("group_size", cfg.get("group_size"))
    set_from_config("rounding_delta", cfg.get("rounding_delta"))
    set_from_config("recovered_beta", cfg.get("gaussian_beta"))
    set_from_config("activation_quant", cfg.get("activation_quant"))
    set_from_config("activation_bits", cfg.get("activation_bits"))
    set_from_config("activation_scale_method", cfg.get("activation_scale_method"))
    set_from_config("activation_symmetric", cfg.get("activation_symmetric"))
    set_from_config("activation_clip_percentile", cfg.get("activation_clip_percentile"))
    set_from_config("backend", cfg.get("backend"))
    set_from_config("ignore_layers", cfg.get("ignore_layers"))
    set_from_config("quantize_lm_head", cfg.get("quantize_lm_head"))

    if "bits" not in provided and args.bits is None:
        weight_bits = cfg.get("weight_bits", None)
        if isinstance(weight_bits, (list, tuple)):
            args.bits = int(weight_bits[0])
        elif weight_bits is not None:
            args.bits = int(weight_bits)

    if "tasks" not in provided and cfg.get("tasks") is not None:
        args.tasks = _format_yaml_list(cfg.get("tasks"))

    if "recovered_tau_candidates" not in provided:
        vals = cfg.get("recovered_tau_candidates", None)
        if vals is not None:
            args.recovered_tau_candidates = [float(x) for x in vals]

    if "recovered_tau_lmhead" not in provided:
        if "recovered_tau_lmhead" in cfg:
            val = cfg.get("recovered_tau_lmhead")
            args.recovered_tau_lmhead = None if val is None else float(val)
        else:
            # A candidate list here means “auto”, which uses the same SVD path.
            # Current ReRound code does not need a separate CLI value for it.
            args.recovered_tau_lmhead = None

    if args.base_model is None:
        raise ValueError("base_model was not provided and was not found in the ReRound config.")

    # recovered_state is different from quant_state.
    # quant_state is only a scale / zero-point cache and can be omitted.
    # ReRound needs recovered_state because it contains the recovered weights.
    if (
        str(getattr(args, "quant_method", "")).lower() == "recovered"
        and getattr(args, "recovered_state", None) is None
    ):
        args.recovered_state = (
            f"checkpoints/recovered/{args.model_key}_recovered_state_dict.pt"
        )

    return args

def set_torch_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    args = apply_reround_yaml(parse_args())

    cfg = load_yaml(args.task_config)
    selected_tasks = resolve_tasks(args.tasks, cfg)

    model_short = short_model_name(args.base_model)
    tag = precision_tag(args.bits)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_tag = args.tasks.replace(",", "-").replace("/", "_")

    # Run name
    if args.run_name is None:
        run_name = f"{model_short}_{tag}_{task_tag}"
    else:
        run_name = args.run_name

    results_dir = Path(args.results_dir)
    logs_dir = Path(args.logs_dir)

    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Log keeps timestamp, result files do not.
    log_file = logs_dir / f"{run_name}_{timestamp}.log"
    logger = setup_logger(log_file)

    env_info = collect_env_info()

    run_info = {
        "run_name": run_name,
        "timestamp": timestamp,
        "model_name": model_short,
        "base_model": args.base_model,
        "precision": tag,
        "bits": args.bits,
        "is_quantized": args.bits is not None,
        "selected_tasks": selected_tasks,
        "args": vars(args),
        "environment": env_info,
    }

    logger.info("Run start")
    logger.info(f"Run name: {run_name}")
    logger.info(f"Precision: {tag}")
    logger.info(f"Selected tasks: {selected_tasks}")
    logger.info("Arguments:")
    logger.info(json.dumps(make_serializable(vars(args)), indent=2))
    logger.info("Environment:")
    logger.info(json.dumps(make_serializable(env_info), indent=2))

    # Run-level metadata.
    save_yaml(run_info, results_dir / f"{run_name}_run_info.yaml")

    if args.dry_run:
        logger.info("Dry run only. Exiting before model loading.")
        return

    random.seed(args.seed)
    set_torch_seed(args.quant_seed)
    logger.info(
        "Quantization torch seed set: quant_seed=%d",
        args.quant_seed,
    )

    if torch.cuda.is_available():
        # torch.cuda.manual_seed_all(args.torch_seed)
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer = load_model_and_tokenizer(args, logger)

    logger.info("Model:\n%s", model)

    # Reset torch seed for lm-eval after stochastic quantization
    set_torch_seed(args.torch_seed)

    logger.info(
        "Torch seed reset for lm-eval: torch_seed=%d",
        args.torch_seed,
    )

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        device=args.device,
    )

    for task_key in selected_tasks:
        if task_key not in cfg["tasks"]:
            raise ValueError(f"Task {task_key} not found in config.")

        task_cfg = cfg["tasks"][task_key]

        lm_eval_task = task_cfg["lm_eval_task"]
        num_fewshot = int(task_cfg.get("num_fewshot", 0))
        primary_metric = task_cfg["primary_metric"]
        gen_kwargs = task_cfg.get("gen_kwargs", None)
        eval_type = task_cfg.get("eval_type", "")

        task_result_path = results_dir / f"{run_name}_{task_key}_result.yaml"
        task_raw_path = results_dir / f"{run_name}_{task_key}_raw.json"
        task_table_path = results_dir / f"{run_name}_{task_key}_lmeval_table.txt"
        task_error_path = results_dir / f"{run_name}_{task_key}_error.txt"
        task_error_yaml_path = results_dir / f"{run_name}_{task_key}_error.yaml"

        if task_raw_path.exists() and args.skip_existing:
            logger.info(f"Skipping existing task result: {task_key}")
            continue

        logger.info("Task start")
        logger.info(
            f"Task={task_key} | lm_eval_task={lm_eval_task} | "
            f"fewshot={num_fewshot} | metric={primary_metric} | "
            f"eval_type={eval_type} | gen_kwargs={gen_kwargs}"
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.time()

        try:
            unsafe_tasks = {"humaneval", "humaneval_instruct"}
            confirm_unsafe = any(t in unsafe_tasks for t in args.tasks.split(","))

            results = simple_evaluate(
                model=lm,
                tasks=[lm_eval_task],
                num_fewshot=num_fewshot,
                batch_size=args.batch_size,
                device=args.device,
                limit=args.limit,
                gen_kwargs=gen_kwargs,
                random_seed=args.seed,
                numpy_random_seed=args.numpy_seed,
                torch_random_seed=args.torch_seed,
                fewshot_random_seed=args.fewshot_seed,
                confirm_run_unsafe_code=confirm_unsafe,
            )

            elapsed = time.time() - start

            # Keep raw lm-eval output, but omit the verbose environment string.
            results.pop("pretty_env_info", None)
            save_json(results, task_raw_path)

            # Save official lm-eval printed table.
            save_lmeval_table(results, task_table_path, logger=logger)

            task_result = results["results"][lm_eval_task]
            metric_val, stderr_val, matched_metric = get_metric_value(
                task_result,
                primary_metric,
            )

            score = None if metric_val is None else round(float(metric_val) * 100, 4)
            stderr = None if stderr_val is None else round(float(stderr_val) * 100, 4)

            # Clean task result file.
            task_output = {
                "task": task_key,
                "lm_eval_task": lm_eval_task,
                "model_name": model_short,
                "base_model": args.base_model,
                "precision": tag,
                "bits": args.bits,
                "dtype": args.dtype,
                "num_fewshot": num_fewshot,
                "eval_type": eval_type,
                "metric": primary_metric,
                "matched_metric": matched_metric,
                "score": score,
                "stderr": stderr,
                "elapsed_sec": round(elapsed, 2),
                "timestamp": timestamp,
                "run_name": run_name,
                "quant_state": args.quant_state,
                "limit": args.limit,
            }

            save_yaml(task_output, task_result_path)

            logger.info(
                f"Finished {task_key}: "
                f"{primary_metric}={score}, stderr={stderr}, matched_metric={matched_metric}"
            )
            logger.info(f"Elapsed seconds: {elapsed:.2f}")
            logger.info(f"Saved clean result: {task_result_path}")
            logger.info(f"Saved raw result: {task_raw_path}")
            logger.info(f"Saved lm-eval table: {task_table_path}")

        except Exception as e:
            elapsed = time.time() - start
            err = traceback.format_exc()

            logger.error(f"Task failed: {task_key}")
            logger.error(err)

            error_output = {
                "task": task_key,
                "lm_eval_task": lm_eval_task,
                "model_name": model_short,
                "base_model": args.base_model,
                "precision": tag,
                "bits": args.bits,
                "dtype": args.dtype,
                "error": str(e),
                "elapsed_sec": round(elapsed, 2),
                "timestamp": timestamp,
                "run_name": run_name,
            }

            save_yaml(error_output, task_error_yaml_path)

            with open(task_error_path, "w") as f:
                f.write(err)

            logger.info(f"Saved error yaml: {task_error_yaml_path}")
            logger.info(f"Saved error traceback: {task_error_path}")

            if not args.continue_on_error:
                raise

    logger.info("Run finished")
    logger.info(f"Saved results to: {results_dir}")
    logger.info(f"Saved log file: {log_file}")
    logger.info("Done.")


if __name__ == "__main__":
    main()