#!/usr/bin/env bash
set -e

DATA_ROOT=/workspace/mount1/data
OUTPUT_ROOT=/workspace/gaussian-splatting/output/mount1

SCENES=(09 10 11 19 21_sam 22 24_sam 25 27)

cd /workspace/gaussian-splatting

for scene in "${SCENES[@]}"; do
    echo "=========================================="
    echo "Training scene: ${scene}"
    echo "=========================================="
    python train.py \
        -s "${DATA_ROOT}/${scene}" \
        -m "${OUTPUT_ROOT}/${scene}" \
        -r 1 \
        --test_iterations 2000 5000 20000 30000 \
        --eval
done
