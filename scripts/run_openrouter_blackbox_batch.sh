#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "OPENROUTER_API_KEY is not set" >&2
  exit 1
fi

VISION_MODEL="${VISION_MODEL:-openai/gpt-4.1-mini}"
TEXT_MODEL="${TEXT_MODEL:-openai/gpt-4.1-mini}"
BASE_URL="${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}"
PYTHON_BIN="${PYTHON_BIN:-/home/gpuadmin/anaconda3/envs/foa_fresh/bin/python}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HYDRA_FULL_ERROR=1

RUN_DIRS=(
  "outputs/runs/2026-06-26_foa_phaseB_mvp50_s300_3sur_FOA_50_evalmerge"
  "outputs/carrier_ablation/ps_lowattn/2026-06-05_150000_attack_foa_sh_ps_lowattn_50_evalmerge"
  "outputs/carrier_ablation/random/2026-06-05_095544_attack_foa_sh_random_50_evalmerge"
  "outputs/carrier_ablation/attn_lowps/2026-06-26_attack_foa_sh_attn_lowps_49_evalmerge"
)

for run_dir in "${RUN_DIRS[@]}"; do
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start ${run_dir} ===="

  "${PYTHON_BIN}" blackbox_text_generation.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=openrouter \
    blackbox.vision_model="${VISION_MODEL}" \
    blackbox.text_model="${TEXT_MODEL}" \
    blackbox.base_url="${BASE_URL}"

  "${PYTHON_BIN}" gpt_evaluate.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=openrouter \
    blackbox.vision_model="${VISION_MODEL}" \
    blackbox.text_model="${TEXT_MODEL}" \
    blackbox.base_url="${BASE_URL}"

  "${PYTHON_BIN}" keyword_matching_gpt.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=openrouter \
    blackbox.vision_model="${VISION_MODEL}" \
    blackbox.text_model="${TEXT_MODEL}" \
    blackbox.base_url="${BASE_URL}"

  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ${run_dir} ===="
done
