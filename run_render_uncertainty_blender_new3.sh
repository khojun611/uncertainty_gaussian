#!/bin/bash

OUTPUT_DIR="output/blender_new3"

for scene in "$OUTPUT_DIR"/*/; do
    scene_name=$(basename "$scene")
    echo "=== Rendering: $scene_name ==="
    python render_uncertainty2.py -m "${OUTPUT_DIR}/${scene_name}"
done

echo "=== All done ==="
