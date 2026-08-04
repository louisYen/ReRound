#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Base fine-tuning for LLM weight recovery with diffusion.
# This script runs multiple Hugging Face LLMs.
# ============================================================

# ------------------------------------------------------------
# Accelerator config
# ------------------------------------------------------------
ACC_CFG_TRAIN="configs/accelerate_train.yaml"
ACC_CFG_EVAL="configs/accelerate_eval_single_gpu.yaml"

# ------------------------------------------------------------
# Main experiment config
# ------------------------------------------------------------
SEED=1
#EPOCHS=5
EPOCHS=1
BATCH_SIZE=32

#TRAIN_LENGTH="1_000_000"
TRAIN_LENGTH="256"
TRAIN_LENGTH="${TRAIN_LENGTH//_/}"

# Resolution used to reshape / represent weights for diffusion.
WEIGHT_GRID_RES=64

# Bit-depth setting:
# LOWPREC_BIT: low-precision weight signal input.
# COND_BIT: conditioning bit-depth.
# TARGET_BIT: target precision. 32 means FP32 / full precision, not W32 quantization.
LOWPREC_BIT=2
COND_BIT=2
TARGET_BIT=32

# Rounding modes:
# sr = stochastic rounding.
# nr = nearest rounding, also called RTN (round-to-nearest).
TRAIN_ROUND_MODE="sr"
EVAL_ROUND_MODE="nr"

DO_TRAIN=true
DO_EVAL=true

LOG_ROOT="logs/cond_weight_recons"

AUX_CHANNELS=3
VAL_EVERY=8000000 # deprecated
MAX_VAL_IMGS=20 # deprecated
EVAL_BATCH_SIZE=128

# ------------------------------------------------------------
# Hugging Face model names
# ------------------------------------------------------------
HF_MODEL_NAMES=(
  "allenai/OLMo-2-0425-1B"
)

model_log_name() {
  case "$1" in
    "allenai/OLMo-2-0425-1B") echo "olmo2_1b" ;;
    *)
      echo "Unknown Hugging Face model name: $1" >&2
      exit 1
      ;;
  esac
}

target_precision_tag() {
  if [[ "${TARGET_BIT}" == "32" ]]; then
    echo "fp${TARGET_BIT}"
  else
    echo "${TARGET_BIT}b"
  fi
}

# ------------------------------------------------------------
# Main loop
# ------------------------------------------------------------
for WEIGHT_SOURCE_MODEL_NAME in "${HF_MODEL_NAMES[@]}"; do
  MODEL_LOG_NAME="$(model_log_name "${WEIGHT_SOURCE_MODEL_NAME}")"

  TARGET_PRECISION_TAG="$(target_precision_tag)"
  BIT_TAG="low${LOWPREC_BIT}b_cond${COND_BIT}b_target${TARGET_PRECISION_TAG}"
  TARGET_DIR="${LOG_ROOT}/${MODEL_LOG_NAME}/${BIT_TAG}"

  echo "================================================================"
  echo "HF model     : ${WEIGHT_SOURCE_MODEL_NAME}"
  echo "Log name     : ${MODEL_LOG_NAME}"
  echo "Target dir   : ${TARGET_DIR}"
  echo "Bits         : ${LOWPREC_BIT}b -> ${COND_BIT}b -> FP32"
  echo "Weight grid  : ${WEIGHT_GRID_RES}"
  echo "Do train     : ${DO_TRAIN}"
  echo "Do eval      : ${DO_EVAL}"
  echo "================================================================"

  if [[ "${DO_TRAIN}" == "true" ]]; then
    accelerate launch \
      --config_file "${ACC_CFG_TRAIN}" \
      scripts/train_llm_weight_recovery.py \
      --dist_mode accelerate \
      --doCN \
      --logdir "${TARGET_DIR}" \
      --aux_channels "${AUX_CHANNELS}" \
      --val_every "${VAL_EVERY}" \
      --max_val_imgs "${MAX_VAL_IMGS}" \
      --seed "${SEED}" \
      --batch_size "${BATCH_SIZE}" \
      --lowprec_bit_depth "${LOWPREC_BIT}" \
      --cond_bit_depth "${COND_BIT}" \
      --target_bit_depth "${TARGET_BIT}" \
      --num_epochs "${EPOCHS}" \
      --val_res "${WEIGHT_GRID_RES}" \
      --round_mode "${TRAIN_ROUND_MODE}" \
      --train_length "${TRAIN_LENGTH}" \
      --weight_source_model_name "${WEIGHT_SOURCE_MODEL_NAME}" \
      --include_lm_head \
      --tune_controlnet
  fi

  if [[ "${DO_EVAL}" == "true" ]]; then
    accelerate launch \
      --config_file "${ACC_CFG_EVAL}" \
      scripts/train_llm_weight_recovery.py \
      --dist_mode accelerate \
      --doCN \
      --logdir "${TARGET_DIR}" \
      --aux_channels "${AUX_CHANNELS}" \
      --seed "${SEED}" \
      --lowprec_bit_depth "${LOWPREC_BIT}" \
      --cond_bit_depth "${COND_BIT}" \
      --target_bit_depth "${TARGET_BIT}" \
      --split "test" \
      --eval \
      --resume "${TARGET_DIR}/finetune/ckpt.pt" \
      --round_mode "${EVAL_ROUND_MODE}" \
      --val_res "${WEIGHT_GRID_RES}" \
      --max_val_imgs 0 \
      --batch_size "${EVAL_BATCH_SIZE}" \
      --do_recovery \
      --weight_source_model_name "${WEIGHT_SOURCE_MODEL_NAME}" \
      --include_lm_head \
      --tune_controlnet \
      --amp
  fi

done
