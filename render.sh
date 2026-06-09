ROOT="output/blender_new3"

for d in "$ROOT"/*/; do
  [ -d "$d" ] || continue
  echo "=== Running: $d ==="
  python render_uncertainty2.py  -m "$d"
  python metrics.py -m "$d"
done
