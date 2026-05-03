#!/usr/bin/env bash
set -euo pipefail

SCENE="${1:-bonsai}"
IN_DIR="output/${SCENE}/stage1_renders"
OUT_DIR="assets"
OUT="${OUT_DIR}/${SCENE}_novel_views.gif"
DELAY="${DELAY:-20}"

mkdir -p "$OUT_DIR"

shopt -s nullglob
frames=("$IN_DIR"/final_novel_*.png)

if [ ${#frames[@]} -eq 0 ]; then
    echo "No images found at $IN_DIR/final_novel_*.png" >&2
    exit 1
fi

magick -delay "$DELAY" -loop 0 "${frames[@]}" -layers Optimize "$OUT"

echo "Wrote $OUT (${#frames[@]} frames)"
