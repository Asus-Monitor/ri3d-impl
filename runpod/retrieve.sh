#!/usr/bin/env bash
set -uo pipefail

SERVER="${SERVER:-}"
USERT="${USERT:-root}"
SSH_PORT="${SSH_PORT:-58169}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/ri3d}"

if [[ -z "$SERVER" ]]; then
    echo "error: set SERVER (e.g. SERVER=1.2.3.4 $0 ...)" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo "usage: $0 <subpath> [<subpath>...]" >&2
    echo "  e.g. $0 output/bonsai/stage1_renders output/bonsai/stage2_renders" >&2
    echo "  paths are relative to the project root on both ends" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_BASE="$REPO_ROOT/../output"
mkdir -p "$LOCAL_BASE"
LOCAL_BASE="$(cd "$LOCAL_BASE" && pwd)"
SSH_CMD="ssh -p $SSH_PORT -i $SSH_KEY"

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

fail=0
for raw in "$@"; do
    sub="${raw#/}"
    sub="${sub%/}"
    if [[ -z "$sub" ]]; then
        continue
    fi
    local_dest="$LOCAL_BASE/$sub"
    mkdir -p "$local_dest"
    echo "==> $sub"
    if ! rsync -avz --human-readable \
        -e "$SSH_CMD" \
        "$USERT@$SERVER:$REMOTE_DIR/$sub/" "$local_dest/"; then
        echo "  rsync failed for $sub" >&2
        fail=1
    fi
done
exit $fail
