#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <label> <provider> <model_path> <device>" >&2
  exit 1
fi

LABEL="$1"
PROVIDER="$2"
MODEL_PATH="$3"
DEVICE="$4"
PYTHON_BIN="${PYTHON_BIN:-/home/gpuadmin/anaconda3/envs/foa_fresh/bin/python}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HYDRA_FULL_ERROR=1

RUN_DIRS=(
  "outputs/runs/2026-06-26_foa_phaseB_mvp50_s300_3sur_FOA_50_evalmerge"
  "outputs/carrier_ablation/attention_only/2026-06-05_094234_attack_foa_sh_attention_only_50_evalmerge"
  "outputs/carrier_ablation/patchscore_only/2026-06-05_094235_attack_foa_sh_patchscore_only_50_evalmerge"
  "outputs/carrier_ablation/ps_lowattn/2026-06-05_150000_attack_foa_sh_ps_lowattn_50_evalmerge"
  "outputs/carrier_ablation/random/2026-06-05_095544_attack_foa_sh_random_50_evalmerge"
  "outputs/carrier_ablation/attn_lowps/2026-06-26_attack_foa_sh_attn_lowps_49_evalmerge"
)

echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) model ${LABEL} provider=${PROVIDER} device=${DEVICE} ===="

for run_dir in "${RUN_DIRS[@]}"; do
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start ${LABEL} ${run_dir} ===="

  if ! "${PYTHON_BIN}" blackbox_text_generation.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider="${PROVIDER}" \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} blackbox_text_generation failed for ${run_dir}" >&2
  fi

  if ! "${PYTHON_BIN}" gpt_evaluate.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider="${PROVIDER}" \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} gpt_evaluate failed for ${run_dir}" >&2
  fi

  if ! "${PYTHON_BIN}" keyword_matching_gpt.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider="${PROVIDER}" \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} keyword_matching_gpt failed for ${run_dir}" >&2
  fi

  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ${LABEL} ${run_dir} ===="
done
