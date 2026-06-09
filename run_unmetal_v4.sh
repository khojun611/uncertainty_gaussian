#!/usr/bin/env bash
set -Eeuo pipefail

cd /workspace/gaussian-splatting

python render_uncertainty4.py -m output/blender_new3/unmetal
