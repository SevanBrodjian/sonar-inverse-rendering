#!/usr/bin/env bash
# Train BathCNN on the full training set.
#
# Usage (from the sonar-inverse-rendering project root):
#   bash BathCNN/train.sh [DATA_DIR] [CHECKPOINT_DIR]
#
# DATA_DIR must contain in_dist_train/ and in_dist_val/ subdirectories.
# Defaults to ./datasets if not specified.

set -euo pipefail

DATA_DIR="${1:-./datasets}"
CHECKPOINT_DIR="${2:-./checkpoints}"

python -m BathCNN.train \
    --data-dir "${DATA_DIR}" \
    --target-type deviations_m \
    --batch-size 4 \
    --epochs 200 \
    --checkpoint-dir "${CHECKPOINT_DIR}"
