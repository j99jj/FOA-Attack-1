#!/usr/bin/env bash
set -euo pipefail

# Run A/B with fixed optimizer=fgsm and fixed generation budget.
# This script intentionally mirrors the user's confirmed runtime overrides.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/gpuadmin/anaconda3/envs/foa_fresh/bin/python"

cd "$REPO_ROOT"

COMMON_ARGS=(
  "attack=fgsm"
  "data.num_samples=100"
  "optim.steps=300"
  "seed=2023"
  "model.device=cuda:0"
  "wandb.entity=offline"
)

# 1) Original FOA
"$PYTHON_BIN" FOAttack.py \
  "attack_mode=foa" \
  "data.output=./foa_attack_output/ab_foa_fgsm_n100_s300" \
  "${COMMON_ARGS[@]}"

# 2) Hybrid (FOA + FA-S2H)
"$PYTHON_BIN" FOAttack.py \
  "attack_mode=hybrid" \
  "data.output=./foa_attack_output/ab_hybrid_fgsm_n100_s300" \
  "${COMMON_ARGS[@]}"
