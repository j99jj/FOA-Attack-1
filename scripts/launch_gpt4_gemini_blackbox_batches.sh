#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="${ROOT_DIR}/scripts/run_remote_model_blackbox_batch.sh"
LOG_DIR="${ROOT_DIR}/logs/remote_blackbox_batches"

mkdir -p "${LOG_DIR}"
chmod +x "${RUNNER}"

tmux new-session -d -s gpt4_blackbox_batch \
  "cd ${ROOT_DIR} && ${RUNNER} gpt4o gpt4o gpt-4o gpt-4o > ${LOG_DIR}/gpt4o.log 2>&1"

tmux new-session -d -s gemini_blackbox_batch \
  "cd ${ROOT_DIR} && ${RUNNER} gemini gemini gemini-2.0-flash gemini-2.0-flash > ${LOG_DIR}/gemini.log 2>&1"

tmux ls
