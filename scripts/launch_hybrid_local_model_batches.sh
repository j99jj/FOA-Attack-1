#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="${ROOT_DIR}/scripts/run_local_model_blackbox_single.sh"
RUN_DIR="outputs/runs/2026-06-27_foa_sh_phaseB_mvp50_s300_3sur_FOA-SH-Hybrid_50_evalmerge"
LOG_DIR="${ROOT_DIR}/logs/hybrid_local_models"

mkdir -p "${LOG_DIR}"
chmod +x "${RUNNER}"

QWEN3B="/home/gpuadmin/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
QWEN7B="/home/gpuadmin/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
LLAVA15="/home/gpuadmin/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
LLAVA16="/home/gpuadmin/models--llava-hf--llava-v1.6-vicuna-7b-hf/snapshots/c916e6cdcd760b4cecd1dd4907f84ac649f93b23"
GEMMA34B="/home/gpuadmin/.cache/huggingface/hub/models--google--gemma-3-4b-it"
GEMMA312B="/home/gpuadmin/.cache/huggingface/hub/models--google--gemma-3-12b-it"

tmux new-session -d -s hybrid_gpu0 \
  "cd ${ROOT_DIR} && ${RUNNER} ${RUN_DIR} qwen2.5-vl-3b local_qwen25vl ${QWEN3B} cuda:0 > ${LOG_DIR}/qwen25vl3b.log 2>&1 && ${RUNNER} ${RUN_DIR} gemma-3-4b local_gemma3 ${GEMMA34B} cuda:0 > ${LOG_DIR}/gemma34b.log 2>&1"

tmux new-session -d -s hybrid_gpu1 \
  "cd ${ROOT_DIR} && ${RUNNER} ${RUN_DIR} llava-1.5-7b local_llava ${LLAVA15} cuda:1 > ${LOG_DIR}/llava15.log 2>&1 && ${RUNNER} ${RUN_DIR} qwen2.5-vl-7b local_qwen25vl ${QWEN7B} cuda:1 > ${LOG_DIR}/qwen25vl7b.log 2>&1"

tmux new-session -d -s hybrid_gpu2 \
  "cd ${ROOT_DIR} && ${RUNNER} ${RUN_DIR} llava-1.6-7b local_llava ${LLAVA16} cuda:2 > ${LOG_DIR}/llava16.log 2>&1"

tmux new-session -d -s hybrid_gpu3 \
  "cd ${ROOT_DIR} && ${RUNNER} ${RUN_DIR} gemma-3-12b local_gemma3 ${GEMMA312B} cuda:3 > ${LOG_DIR}/gemma312b.log 2>&1"

tmux ls
