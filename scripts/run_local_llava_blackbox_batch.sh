#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/gpuadmin/anaconda3/envs/foa_fresh/bin/python}"
MODEL_PATH="${FOA_LOCAL_VLM_PATH:-/home/gpuadmin/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9}"
DEVICE="${LOCAL_VLM_DEVICE:-cuda:0}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HYDRA_FULL_ERROR=1
export FOA_LOCAL_VLM_PATH="${MODEL_PATH}"

RUN_DIRS=(
  "outputs/runs/2026-06-26_foa_phaseB_mvp50_s300_3sur_FOA_50_evalmerge"
  "outputs/carrier_ablation/attention_only/2026-06-05_094234_attack_foa_sh_attention_only_50_evalmerge"
  "outputs/carrier_ablation/patchscore_only/2026-06-05_094235_attack_foa_sh_patchscore_only_50_evalmerge"
  "outputs/carrier_ablation/ps_lowattn/2026-06-05_150000_attack_foa_sh_ps_lowattn_50_evalmerge"
  "outputs/carrier_ablation/random/2026-06-05_095544_attack_foa_sh_random_50_evalmerge"
  "outputs/carrier_ablation/attn_lowps/2026-06-26_attack_foa_sh_attn_lowps_49_evalmerge"
)

for run_dir in "${RUN_DIRS[@]}"; do
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start ${run_dir} ===="

  if ! "${PYTHON_BIN}" blackbox_text_generation.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=local_llava \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) blackbox_text_generation failed for ${run_dir}" >&2
  fi

  if ! "${PYTHON_BIN}" gpt_evaluate.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=local_llava \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) gpt_evaluate failed for ${run_dir}" >&2
  fi

  if ! "${PYTHON_BIN}" keyword_matching_gpt.py \
    blackbox.run_dir="${run_dir}" \
    blackbox.provider=local_llava \
    blackbox.model_name="${MODEL_PATH}" \
    blackbox.vision_model="${MODEL_PATH}" \
    blackbox.text_model="${MODEL_PATH}" \
    model.device="${DEVICE}"; then
    echo "WARN $(date -u +%Y-%m-%dT%H:%M:%SZ) keyword_matching_gpt failed for ${run_dir}" >&2
  fi

  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ${run_dir} ===="
done
