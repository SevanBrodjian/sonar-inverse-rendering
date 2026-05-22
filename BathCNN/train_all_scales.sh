#!/usr/bin/env bash
# Train BathCNN across multiple dataset sizes to evaluate data efficiency.
# Trains separate models for 1, 10, 100, 1000, and 10000 training samples,
# writing checkpoints to ./checkpoints_<size> for each run.
#
# Usage (from the sonar-inverse-rendering project root):
#   bash BathCNN/train_sizes.sh [DATA_DIR]
#
# DATA_DIR must contain in_dist_train/ and in_dist_val/ subdirectories.
# Defaults to ./datasets if not specified.

set -euo pipefail

DATA_DIR="${1:-./datasets}"

for size in 1 10 100 1000 10000; do
    echo "=== Training with ${size} sample(s) ==="
    python -m BathCNN.train \
        --data-dir "${DATA_DIR}" \
        --len_dataset "${size}" \
        --target-type deviations_m \
        --batch-size 4 \
        --epochs 200 \
        --checkpoint-dir "./checkpoints_${size}"
done
