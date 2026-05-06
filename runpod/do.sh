#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

source ./runpod/env-set.sh
./utils/install_dust3r.sh
pip install -r ./requirements.txt
time python src/run_pipeline.py --prep --train_loo --train_repair --scene dataset/bonsai/
