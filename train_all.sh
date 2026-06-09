#!/usr/bin/env bash
set -e

DATA_ROOT="../mount1/marigold/blender_new"
OUT_ROOT="output/blender_new3"

for scene_dir in "$DATA_ROOT"/*; do
  [ -d "$scene_dir" ] || continue
  scene_name=$(basename "$scene_dir")

  echo "=== Training: $scene_name ==="
  python train.py -s "$scene_dir" -m "$OUT_ROOT/${scene_name}_wopcc" --eval
done