#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <run_dir> <label> <provider> <model_path> <device>" >&2
  exit 1
fi

RUN_DIR="$1"
LABEL="$2"
PROVIDER="$3"
MODEL_PATH="$4"
DEVICE="$5"
PYTHON_BIN="${PYTHON_BIN:-/home/gpuadmin/anaconda3/envs/foa_fresh/bin/python}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HYDRA_FULL_ERROR=1

echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start ${LABEL} ${RUN_DIR} provider=${PROVIDER} device=${DEVICE} ===="

"${PYTHON_BIN}" blackbox_text_generation.py \
  blackbox.run_dir="${RUN_DIR}" \
  blackbox.provider="${PROVIDER}" \
  blackbox.model_name="${MODEL_PATH}" \
  blackbox.vision_model="${MODEL_PATH}" \
  blackbox.text_model="${MODEL_PATH}" \
  model.device="${DEVICE}"

"${PYTHON_BIN}" gpt_evaluate.py \
  blackbox.run_dir="${RUN_DIR}" \
  blackbox.provider="${PROVIDER}" \
  blackbox.model_name="${MODEL_PATH}" \
  blackbox.vision_model="${MODEL_PATH}" \
  blackbox.text_model="${MODEL_PATH}" \
  model.device="${DEVICE}"

"${PYTHON_BIN}" keyword_matching_gpt.py \
  blackbox.run_dir="${RUN_DIR}" \
  blackbox.provider="${PROVIDER}" \
  blackbox.model_name="${MODEL_PATH}" \
  blackbox.vision_model="${MODEL_PATH}" \
  blackbox.text_model="${MODEL_PATH}" \
  model.device="${DEVICE}"

echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ${LABEL} ${RUN_DIR} ===="
