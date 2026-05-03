#!/usr/bin/env bash
set -euo pipefail

# Build a side-by-side comparison image for each matching filename across
# one or more render directories. Each panel is annotated with its source
# DIR's basename. If OUT_DIR already exists, it is archived to OUT_DIR.N
# (next free N) so previous comparisons are preserved.

usage() {
    cat <<EOF
Usage: $0 [-o OUT_DIR] [-p PATTERN] DIR [DIR ...]

  -o OUT_DIR   where to write comparison images
               (default: <parent of first DIR>/compare)
  -p PATTERN   glob of images to compare inside each DIR
               (default: final_novel_*.png)
EOF
}

OUT_DIR=""
PATTERN="final_novel_*.png"

while [ $# -gt 0 ]; do
    case "$1" in
        -o) OUT_DIR="$2"; shift 2 ;;
        -p) PATTERN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
        *) break ;;
    esac
done

if [ $# -lt 1 ]; then
    usage >&2
    exit 1
fi

DIRS=("$@")

for dir in "${DIRS[@]}"; do
    if [ ! -d "$dir" ]; then
        echo "Directory not found: $dir" >&2
        exit 1
    fi
done

if [ -z "$OUT_DIR" ]; then
    OUT_DIR="$(dirname "${DIRS[0]}")/compare"
fi

if [ -e "$OUT_DIR" ]; then
    n=1
    while [ -e "${OUT_DIR}.${n}" ]; do
        n=$((n + 1))
    done
    mv "$OUT_DIR" "${OUT_DIR}.${n}"
    echo "Archived previous comparisons: ${OUT_DIR}.${n}"
fi

mkdir -p "$OUT_DIR"
echo "Output directory: $OUT_DIR"

shopt -s nullglob

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

for dir in "${DIRS[@]}"; do
    label=$(basename "$dir")
    images=("$dir"/$PATTERN)
    if [ ${#images[@]} -eq 0 ]; then
        echo "No images matching '$PATTERN' in $dir" >&2
        exit 1
    fi

    for img in "${images[@]}"; do
        name=$(basename "$img")
        out="$OUT_DIR/$name"
        labeled="$tmpdir/$name"

        magick "$img" \
            -gravity north -pointsize 32 -fill white -undercolor '#00000080' \
            -annotate +0+20 " $label " \
            "$labeled"

        if [ -f "$out" ]; then
            magick "$out" "$labeled" +append "$out"
        else
            cp "$labeled" "$out"
        fi
        echo "Wrote $out"
    done
done
