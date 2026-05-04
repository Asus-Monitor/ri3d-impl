#!/usr/bin/env bash
set -euo pipefail

# Render the bonsai stage-1 pipeline progression as a GIF:
#   [stacked inputs]  ->  [pre-cleanup novel views]  ->  [post-cleanup novel views]
#
# All panels share one row whose height equals a single novel-view image.
# The 3 input images are stacked vertically and scaled to fit.
# Headings and arrows are overlaid (white text on a translucent dark box) so
# they don't add height or width to the composition.

OUT="${OUT:-assets/bonsai_pipeline.gif}"
DELAY="${DELAY:-40}"

PARTS=(
    "static:input:output/bonsai/stage1_renders/final_input_*.png"
    "frames:pre cleanup:../stage1_without_cleanup/final_novel_*.png"
    "frames:post cleanup:output/bonsai/stage1_renders/final_novel_*.png"
)

LABEL_PT=32
LABEL_OFFSET=10
ARROW_PT=64
ARROW_FONT="Adwaita-Sans"
UNDERCOLOR="#00000080"

shopt -s nullglob

KINDS=()
LABELS=()
PART_FILES=()
N_FRAMES=0
REF_H=0

for spec in "${PARTS[@]}"; do
    kind="${spec%%:*}"
    rest="${spec#*:}"
    label="${rest%%:*}"
    glob="${rest#*:}"
    files=($glob)
    if [ ${#files[@]} -eq 0 ]; then
        echo "No images matching '$glob'" >&2
        exit 1
    fi
    if [ "$kind" = "frames" ]; then
        if [ "$N_FRAMES" -eq 0 ]; then
            N_FRAMES=${#files[@]}
            REF_H=$(magick identify -format "%h" "${files[0]}")
        elif [ "$N_FRAMES" -ne ${#files[@]} ]; then
            echo "Frame-count mismatch in '$glob'" >&2
            exit 1
        fi
    fi
    KINDS+=("$kind")
    LABELS+=("$label")
    PART_FILES+=("${files[*]}")
done

if [ "$N_FRAMES" -eq 0 ]; then
    echo "Need at least one 'frames:' part to drive the animation" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

# Pre-build static panels (stacked vertically, scaled to REF_H) and record
# each part's pixel width so we can place arrows on the seams later.
declare -a STATIC_IMAGES PART_WIDTHS
for i in "${!KINDS[@]}"; do
    kind="${KINDS[$i]}"
    files=(${PART_FILES[$i]})
    if [ "$kind" = "static" ]; then
        stacked="$tmpdir/static_${i}.png"
        magick "${files[@]}" -append -resize "x${REF_H}" +repage "$stacked"
        STATIC_IMAGES[$i]="$stacked"
        w=$(magick identify -format "%w" "$stacked")
    else
        STATIC_IMAGES[$i]=""
        natural_w=$(magick identify -format "%w" "${files[0]}")
        natural_h=$(magick identify -format "%h" "${files[0]}")
        w=$((natural_w * REF_H / natural_h))
    fi
    PART_WIDTHS[$i]=$w
done

TOTAL_W=0
for w in "${PART_WIDTHS[@]}"; do TOTAL_W=$((TOTAL_W + w)); done

SEAMS=()
acc=0
for i in "${!PART_WIDTHS[@]}"; do
    if [ "$i" -gt 0 ]; then SEAMS+=("$acc"); fi
    acc=$((acc + PART_WIDTHS[i]))
done

echo "Building $N_FRAMES frame(s) at ${TOTAL_W}x${REF_H}..."
frames=()
for f in $(seq 0 $((N_FRAMES - 1))); do
    panels=()
    for i in "${!KINDS[@]}"; do
        if [ "${KINDS[$i]}" = "static" ]; then
            src="${STATIC_IMAGES[$i]}"
        else
            files=(${PART_FILES[$i]})
            src="${files[$f]}"
        fi
        panel="$tmpdir/panel_${f}_${i}.png"
        magick "$src" \
            -resize "x${REF_H}" \
            -gravity north -fill white -undercolor "$UNDERCOLOR" \
            -pointsize "$LABEL_PT" \
            -annotate "+0+${LABEL_OFFSET}" " ${LABELS[$i]} " \
            +repage "$panel"
        panels+=("$panel")
    done

    frame_path="$tmpdir/frame_$(printf '%04d' "$f").png"
    magick "${panels[@]}" +append +repage "$frame_path"

    if [ ${#SEAMS[@]} -gt 0 ]; then
        annotate_args=(-gravity center -fill white -font "$ARROW_FONT" -pointsize "$ARROW_PT")
        for x in "${SEAMS[@]}"; do
            dx=$((x - TOTAL_W / 2))
            annotate_args+=(-annotate "+${dx}+0" "→")
        done
        magick "$frame_path" "${annotate_args[@]}" +repage "$frame_path"
    fi
    frames+=("$frame_path")
done

magick -delay "$DELAY" -loop 0 "${frames[@]}" -layers Optimize "$OUT"
echo "Wrote $OUT (${N_FRAMES} frames)"
