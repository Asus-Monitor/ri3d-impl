#!/usr/bin/env bash
set -euo pipefail

SERVER="${SERVER:-}"
USERT="${USERT:-root}"
SSH_PORT="${SSH_PORT:-58169}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/ri3d}"
SCENE="${SCENE:-}"
N_VIEWS="${N_VIEWS:-3}"

FORCE=0
while getopts "f" opt; do
    case $opt in
    f) FORCE=1 ;;
    *)
        echo "usage: $0 [-f] [extra_path ...]" >&2
        exit 1
        ;;
    esac
done
shift $((OPTIND - 1))
EXTRA_PATHS=("$@")

if [[ -z "$SERVER" ]]; then
    echo "error: set SERVER (e.g. SERVER=1.2.3.4 $0)" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SSH_CMD="ssh -p $SSH_PORT -i $SSH_KEY"

SELECTED=""
if [[ -n "$SCENE" ]]; then
    # Mirrors src/step1_dust3r.py:select_views() so the server picks the same files.
    # Reimplemented in stdlib-only python to avoid pulling in torch/numpy here.
    SELECTED=$(
        SCENE="$SCENE" N_VIEWS="$N_VIEWS" PROJECT_ROOT="$REPO_ROOT" python3 - <<'PY'
import os
from pathlib import Path

SCENE = os.environ["SCENE"]
N_VIEWS = os.environ["N_VIEWS"]
PROJECT_ROOT = Path(os.environ["PROJECT_ROOT"]).resolve()
scene_dir = PROJECT_ROOT / "dataset" / SCENE
if not scene_dir.is_dir():
    raise SystemExit(f"error: scene dir not found: {scene_dir}")

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
all_paths = sorted(p for p in scene_dir.iterdir() if p.suffix.lower() in EXTS)
if not all_paths:
    raise SystemExit(f"error: no images in {scene_dir}")


def resolve_names(names):
    by_name = {p.name: p for p in all_paths}
    out = []
    for n in names:
        n = n.strip()
        if not n:
            continue
        if n in by_name:
            out.append(by_name[n])
        else:
            stem = Path(n).stem
            matches = [p for p in all_paths if p.stem == stem]
            if not matches:
                raise SystemExit(f"error: view {n!r} not found in {scene_dir}")
            out.append(matches[0])
    return out


views_txt = scene_dir / "views.txt"
if views_txt.exists():
    selected = resolve_names(views_txt.read_text().splitlines())
elif not N_VIEWS.isdigit():
    selected = resolve_names(N_VIEWS.split(","))
else:
    n = int(N_VIEWS)
    if len(all_paths) <= n:
        selected = all_paths
    else:
        idx = [int(round(i * (len(all_paths) - 1) / (n - 1))) for i in range(n)]
        selected = [all_paths[i] for i in idx]

# Ship views.txt too so the pipeline reproduces the selection deterministically.
if views_txt.exists():
    selected = list(selected) + [views_txt]

for p in selected:
    print(p.relative_to(PROJECT_ROOT))
PY
    )
    if [[ -z "$SELECTED" ]]; then
        echo "error: view selection produced no files" >&2
        exit 1
    fi
    echo "selected source views for scene '$SCENE' (N_VIEWS=$N_VIEWS):"
    echo "$SELECTED" | sed 's/^/  /'
fi

$SSH_CMD "$USERT@$SERVER" '
    command -v rsync >/dev/null 2>&1 || {
        echo "installing rsync on remote..." >&2
        if command -v apt-get >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq rsync;
        elif command -v dnf     >/dev/null 2>&1; then dnf install -y rsync;
        elif command -v yum     >/dev/null 2>&1; then yum install -y rsync;
        elif command -v apk     >/dev/null 2>&1; then apk add --no-cache rsync;
        else echo "no known package manager on remote; install rsync manually" >&2; exit 1;
        fi
    }
'
$SSH_CMD "$USERT@$SERVER" "mkdir -p $REMOTE_DIR"

# Codebase: respect .gitignore (which already excludes dataset/) and skip .git/.
rsync -avz --human-readable \
    --filter=':- .gitignore' \
    --exclude='.git/' \
    -e "$SSH_CMD" \
    "$REPO_ROOT/" "$USERT@$SERVER:$REMOTE_DIR/"

# Selected dataset images: rsync creates dataset/<scene>/ on the remote.
if [[ -n "$SELECTED" ]]; then
    rsync -avz --human-readable \
        --files-from=<(echo "$SELECTED") \
        -e "$SSH_CMD" \
        "$REPO_ROOT/" "$USERT@$SERVER:$REMOTE_DIR/"
fi

# Extra positional paths: send each one preserving its relative location.
# Default skips files already present on remote; pass -f to overwrite.
if [[ ${#EXTRA_PATHS[@]} -gt 0 ]]; then
    extra_flags=()
    if [[ $FORCE -eq 0 ]]; then
        extra_flags+=(--ignore-existing)
        echo "(extra paths: --ignore-existing; pass -f to overwrite)"
    else
        echo "(extra paths: -f, will overwrite remote)"
    fi
    for raw in "${EXTRA_PATHS[@]}"; do
        sub="${raw#/}"
        sub="${sub%/}"
        [[ -z "$sub" ]] && continue
        src="$REPO_ROOT/$sub"
        if [[ ! -e "$src" ]]; then
            echo "  skipping missing local path: $sub" >&2
            continue
        fi
        echo "==> $sub"
        if [[ -d "$src" ]]; then
            $SSH_CMD "$USERT@$SERVER" "mkdir -p $REMOTE_DIR/$sub"
            rsync -avz --human-readable "${extra_flags[@]}" \
                -e "$SSH_CMD" \
                "$src/" "$USERT@$SERVER:$REMOTE_DIR/$sub/"
        else
            parent="$(dirname "$sub")"
            $SSH_CMD "$USERT@$SERVER" "mkdir -p $REMOTE_DIR/$parent"
            rsync -avz --human-readable "${extra_flags[@]}" \
                -e "$SSH_CMD" \
                "$src" "$USERT@$SERVER:$REMOTE_DIR/$sub"
        fi
    done
fi
