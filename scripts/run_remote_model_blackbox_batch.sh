#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <label> <provider> <vision_model> <text_model> [base_url]" >&2
  exit 1
fi

LABEL="$1"
PROVIDER="$2"
VISION_MODEL="$3"
TEXT_MODEL="$4"
BASE_URL="${5:-}"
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
  "outputs/runs/2026-06-27_foa_sh_phaseB_mvp50_s300_3sur_FOA-SH-Hybrid_50_evalmerge"
)

echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) model ${LABEL} provider=${PROVIDER} ===="

for run_dir in "${RUN_DIRS[@]}"; do
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start ${LABEL} ${run_dir} ===="

  args=(
    "blackbox.run_dir=${run_dir}"
    "blackbox.provider=${PROVIDER}"
    "blackbox.vision_model=${VISION_MODEL}"
    "blackbox.text_model=${TEXT_MODEL}"
  )
  if [[ -n "${BASE_URL}" ]]; then
    args+=("blackbox.base_url=${BASE_URL}")
  fi

  if ! "${PYTHON_BIN}" blackbox_text_generation.py "${args[@]}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} blackbox_text_generation failed for ${run_dir}" >&2
  fi

  sleep 5

  if ! "${PYTHON_BIN}" gpt_evaluate.py "${args[@]}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} gpt_evaluate failed for ${run_dir}" >&2
  fi

  sleep 5

  if ! "${PYTHON_BIN}" keyword_matching_gpt.py "${args[@]}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) ${LABEL} keyword_matching_gpt failed for ${run_dir}" >&2
  fi

  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ${LABEL} ${run_dir} ===="
  sleep 10
done
