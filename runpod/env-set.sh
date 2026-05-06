#!/usr/bin/env bash
# Source me (don't execute) so the exports stick: `source ./runpod/env-set.sh`
mkdir -p ~/workspace/hf ~/workspace/pip
pip config set global.cache-dir "$HOME/workspace/pip"
export PIP_CACHE_DIR="$HOME/workspace/pip"
export HF_HOME="$HOME/workspace/hf"
export TORCH_CUDA_ARCH_LIST="12.0"
