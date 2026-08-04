#!/usr/bin/env bash
set -euo pipefail

MODEL_KEY=${1:-${MODEL_KEY:-}}

CONFIG=${CONFIG:-configs/reround.yaml}
GPU_ID=${GPU_ID:-0}
DEVICE=${DEVICE:-cuda:${GPU_ID}}
BATCH_SIZE=${BATCH_SIZE:-auto}

TASKS=${TASKS:-"winogrande,piqa,boolq,siqa"}
USE_QUANT_STATE=${USE_QUANT_STATE:-1}


# ============================================================
# Check model key
# ============================================================

if [[ -z "${MODEL_KEY}" ]]; then
  echo "Usage: bash scripts/reround_w3w4.sh <model_key>"
  echo "Example: bash scripts/reround_w3w4.sh olmo2_1b"
  echo
  echo "Available model keys:"

  python - "${CONFIG}" <<'PY'
import sys
import yaml

with open(sys.argv[1], "r") as f:
    cfg = yaml.safe_load(f)

for key in cfg.get("models", {}):
    print(f"  {key}")
PY

  exit 1
fi


# ============================================================
# Helpers
# ============================================================

tag_float() {
  echo "$1" | sed 's/ /_/g; s/\./p/g'
}


read_config() {
  python - "${CONFIG}" "${MODEL_KEY}" <<'PY'
import shlex
import sys
import yaml

config_path = sys.argv[1]
model_key = sys.argv[2]

with open(config_path, "r") as f:
    obj = yaml.safe_load(f)


def merge(default_cfg, model_cfg):
    cfg = dict(default_cfg or {})
    cfg.update(dict(model_cfg or {}))
    return cfg


def fmt(value):
    if value is None:
        return ""

    if isinstance(value, bool):
        return "1" if value else "0"

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    if isinstance(value, (list, tuple)):
        return " ".join(fmt(v) for v in value)

    return str(value)


models = obj.get("models", {})

if model_key not in models:
    raise SystemExit(
        f"Unknown model_key={model_key}. "
        f"Available: {list(models.keys())}"
    )

cfg = merge(
    obj.get("default", {}),
    models[model_key],
)

fields = [
    "base_model",
    "weight_bits",
    "recovered_tau_candidates",
    "recovered_tau_lmhead",
    "gaussian_beta",
    "quant_method",
    "scale_granularity",
    "group_size",
    "rounding_delta",
    "activation_quant",
    "activation_bits",
    "activation_scale_method",
    "quantize_lm_head",
    "backend",
]

for field in fields:
    print(f"{field}={shlex.quote(fmt(cfg.get(field)))}")
PY
}


eval "$(read_config)"


# ============================================================
# Validate configuration
# ============================================================

if [[ -z "${base_model}" ]]; then
  echo "Missing base_model for ${MODEL_KEY} in ${CONFIG}" >&2
  exit 1
fi


# ============================================================
# Default values and environment overrides
# ============================================================

quant_method=${quant_method:-recovered}
scale_granularity=${scale_granularity:-group}
group_size=${group_size:-128}

rounding_delta=${rounding_delta:-0.10}
gaussian_beta=${gaussian_beta:-8.0}

activation_quant=${ACTIVATION_QUANT:-${activation_quant:-off}}
activation_bits=${ACTIVATION_BITS:-${activation_bits:-16}}
activation_scale_method=${ACTIVATION_SCALE_METHOD:-${activation_scale_method:-token}}

quantize_lm_head=${quantize_lm_head:-1}
backend=${BACKEND:-${backend:-torch}}


# ============================================================
# Parse model settings
# ============================================================

read -r -a BIT_LIST <<< "${weight_bits:-4 3}"
read -r -a TAU_LIST <<< "${recovered_tau_candidates:-0.15 0.25}"

tau_tag=$(tag_float "${TAU_LIST[*]}")
beta_tag=$(tag_float "${gaussian_beta}")
delta_tag=$(tag_float "${rounding_delta}")


# ============================================================
# Optional fixed lm_head tau
# ============================================================

lm_head_args=()
lm_head_tag="auto"

if [[ -n "${recovered_tau_lmhead:-}" ]]; then
  lm_head_args=(
    --recovered_tau_lmhead "${recovered_tau_lmhead}"
  )

  lm_head_tag=$(tag_float "${recovered_tau_lmhead}")
fi


# ============================================================
# Optional lm_head quantization
# ============================================================

quantize_lm_head_args=()

if [[ "${quantize_lm_head}" == "1" ||
      "${quantize_lm_head}" == "true" ]]; then
  quantize_lm_head_args=(
    --quantize_lm_head
  )
fi


# ============================================================
# Run W4 and W3
# ============================================================

for bits in "${BIT_LIST[@]}"; do

  recovered_state="checkpoints/recovered/${MODEL_KEY}_recovered_state_dict.pt"

  quant_state="checkpoints/quant_state/${MODEL_KEY}_w${bits}_${scale_granularity}${group_size}_asym.pt"

  quant_state_args=()

  if [[ "${USE_QUANT_STATE}" == "1" ||
        "${USE_QUANT_STATE}" == "true" ]]; then
    quant_state_args=(
      --quant_state "${quant_state}"
    )
  fi

  activation_tag="a${activation_bits}"

  run_tag="${MODEL_KEY}/w${bits}_${scale_granularity}${group_size}/${activation_tag}/tau-${tau_tag}_lmhead-${lm_head_tag}_delta-${delta_tag}_beta-${beta_tag}"

  logs_dir="logs/reround/${run_tag}"
  results_dir="${logs_dir}/results"

  echo "================================================================"
  echo "Model:          ${MODEL_KEY}"
  echo "Base model:     ${base_model}"
  echo "Tasks:          ${TASKS}"
  echo "Weight bits:    ${bits}"
  echo "Method:         ${quant_method}"
  echo "Granularity:    ${scale_granularity}"
  echo "Group size:     ${group_size}"
  echo "Tau candidates: ${TAU_LIST[*]}"
  echo "lm_head tau:    ${recovered_tau_lmhead:-auto}"
  echo "Delta:          ${rounding_delta}"
  echo "Beta:           ${gaussian_beta}"
  echo "Activation:     ${activation_quant}"
  echo "Recovered file: ${recovered_state}"
  echo "Quant state:    ${quant_state}"
  echo "Logs:           ${logs_dir}"
  echo "================================================================"

  python eval_lm_quant.py \
    --reround_config "${CONFIG}" \
    --model_key "${MODEL_KEY}" \
    --bits "${bits}" \
    --tasks "${TASKS}" \
    --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" \
    "${quant_state_args[@]}" \
    --quant_method "${quant_method}" \
    --scale_granularity "${scale_granularity}" \
    --group_size "${group_size}" \
    --recovered_state "${recovered_state}" \
    --recovered_tau_candidates "${TAU_LIST[@]}" \
    "${lm_head_args[@]}" \
    --rounding_delta "${rounding_delta}" \
    --gaussian_beta "${gaussian_beta}" \
    --activation_quant "${activation_quant}" \
    --activation_bits "${activation_bits}" \
    --activation_scale_method "${activation_scale_method}" \
    "${quantize_lm_head_args[@]}" \
    --backend "${backend}" \
    --logs_dir "${logs_dir}" \
    --results_dir "${results_dir}" \
    --continue_on_error

done
