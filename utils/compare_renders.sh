#!/usr/bin/env bash
set -euo pipefail

OLD_DIR="../stage1_renders"
NEW_DIR="output/bonsai/stage1_renders"
OUT_DIR="output/bonsai/compare"

mkdir -p "$OUT_DIR"

shopt -s nullglob
new_images=("$NEW_DIR"/final_novel_*.png)

if [ ${#new_images[@]} -eq 0 ]; then
    echo "No images found in $NEW_DIR" >&2
    exit 1
fi

for new in "${new_images[@]}"; do
    name=$(basename "$new")
    old="$OLD_DIR/$name"
    out="$OUT_DIR/$name"

    if [ ! -f "$old" ]; then
        echo "Skipping $name (no matching old image at $old)" >&2
        continue
    fi

    magick \
        \( "$old" -gravity north -pointsize 48 -fill white -undercolor '#00000080' \
           -annotate +0+20 ' old ' \) \
        \( "$new" -gravity north -pointsize 48 -fill white -undercolor '#00000080' \
           -annotate +0+20 ' new ' \) \
        +append "$out"

    echo "Wrote $out"
done
