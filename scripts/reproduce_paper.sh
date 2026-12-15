#!/usr/bin/env bash
# Reproduce the main results (Tables 3 and 4): for every backbone config of a dataset,
# train the baseline (N_q = 0) and the paper's best N_q over three random seeds.
# Usage: bash scripts/reproduce_paper.sh crema_d [cuda:0]
#        bash scripts/reproduce_paper.sh all     [cuda:0]
set -euo pipefail

DATASET=${1:?"usage: reproduce_paper.sh DATASET|all [DEVICE]"}
DEVICE=${2:-cuda:0}
if [[ "${DATASET}" == "all" ]]; then CONFIGS=(configs/*/[!_]*.yaml); else CONFIGS=(configs/"${DATASET}"/[!_]*.yaml); fi

for CONFIG in "${CONFIGS[@]}"; do
  for SEED in 0 1 2; do
    python scripts/train.py --config "${CONFIG}" --seed "${SEED}" --device "${DEVICE}" model.num_queries=0
    python scripts/train.py --config "${CONFIG}" --seed "${SEED}" --device "${DEVICE}"
  done
done
python scripts/summarize.py --root outputs
