#!/usr/bin/env bash
# Three seeds x latent-query counts N_q in {4, 8, 16, 32, 64}, as reported in the paper.
# Usage: bash scripts/run_sweep.sh configs/crema_d/qwen_3b.yaml [cuda:0]
set -euo pipefail

CONFIG=${1:?"usage: run_sweep.sh CONFIG [DEVICE]"}
DEVICE=${2:-cuda:0}

for NQ in 4 8 16 32 64; do
  for SEED in 0 1 2; do
    python scripts/train.py --config "${CONFIG}" --seed "${SEED}" --device "${DEVICE}" model.num_queries="${NQ}"
  done
done
