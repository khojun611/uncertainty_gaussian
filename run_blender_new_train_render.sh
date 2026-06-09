#!/usr/bin/env bash
set -Eeuo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/workspace/mount1/marigold/blender_new}"
OUT_ROOT="${OUT_ROOT:-${PROJ_ROOT}/output/blender_new6}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ITERATIONS="${ITERATIONS:-20000}"
TEST_ITERATIONS="5000 20000 30000"

DATASETS=(
  bunny_silver100
  chess2
  gold_duck2
  livingroom2
  bathroom_100
  skull4
  multi_obj1
  multi_obj2
  pumpkin
  apple
  pig
  
  
  vetoben_silver_100
  unmetal
  
)

# Override dataset list via env
if [[ -n "${DATASET_LIST:-}" ]]; then
  IFS="," read -r -a DATASETS <<< "${DATASET_LIST}"
fi

# Skip options
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_RENDER="${SKIP_RENDER:-0}"

cd "${PROJ_ROOT}"

echo "===== Gaussian Splatting: Train + Render (SH energy) ====="
echo "DATA_ROOT  : ${DATA_ROOT}"
echo "OUT_ROOT   : ${OUT_ROOT}"
echo "ITERATIONS : ${ITERATIONS}"
echo "Scenes     : ${DATASETS[*]}"
echo ""

for scene in "${DATASETS[@]}"; do
  src="${DATA_ROOT}/${scene}"
  model_dir="${OUT_ROOT}/${scene}"

  if [[ ! -d "${src}" ]]; then
    echo "[SKIP] ${scene}: source not found (${src})"
    continue
  fi

  # ===== Training =====
  if [[ "${SKIP_TRAIN}" == "0" ]]; then
    echo "========== [TRAIN] ${scene} =========="
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
      ${PYTHON_BIN} train.py \
        -s "${src}" \
        -m "${model_dir}" \
        --eval \
        --test_iterations ${TEST_ITERATIONS}
    echo ""
  fi

  # ===== Rendering (render_uncertainty3.py with SH energy) =====
  if [[ "${SKIP_RENDER}" == "0" ]]; then
    echo "========== [RENDER] ${scene} =========="
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
      ${PYTHON_BIN} render_uncertainty2.py \
        -m "${model_dir}"
    echo ""
  fi

  echo "========== [DONE] ${scene} =========="
  echo ""
done

echo "===== All done! ====="
