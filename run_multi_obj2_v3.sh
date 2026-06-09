#!/usr/bin/env bash
set -Eeuo pipefail

cd /workspace/gaussian-splatting

# 학습
python train.py \
  -s /workspace/mount1/marigold/blender_new/multi_obj2 \
  -m output/blender_new3/multiobject3 \
  --eval \
  --test_iterations 5000 20000 30000

# 렌더링 (SH 안 곱하는 원래 알고리즘)
python render_uncertainty2.py -m output/blender_new3/multiobject3
