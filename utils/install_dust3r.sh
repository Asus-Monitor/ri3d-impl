#!/usr/bin/env bash
# Install DUSt3R (https://github.com/naver/dust3r) per upstream README and
# place its source packages where this repo expects them.
#
# Final layout (matches the imports in src/step1_dust3r.py):
#   src/dust3r/
#   src/croco/
#   src/dust3r_visloc/
#
# Does NOT create or activate a venv/conda env — uses whatever python/pip are
# on PATH. Activate your env first if you want packages installed there.
#
# Usage: ./utils/install_dust3r.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/.dust3r-build"

echo "[dust3r] cloning into ${BUILD_DIR}"
rm -rf "${BUILD_DIR}"
git clone --recursive https://github.com/naver/dust3r "${BUILD_DIR}"

echo "[dust3r] installing requirements"
pip install -r "${BUILD_DIR}/requirements.txt"

if [[ -f "${BUILD_DIR}/requirements_optional.txt" ]]; then
  echo "[dust3r] installing optional requirements"
  pip install -r "${BUILD_DIR}/requirements_optional.txt"
fi

echo "[dust3r] compiling RoPE CUDA kernels (croco/models/curope)"
( cd "${BUILD_DIR}/croco/models/curope" && python setup.py build_ext --inplace )

echo "[dust3r] moving packages into src/"
for pkg in dust3r croco dust3r_visloc; do
  src="${BUILD_DIR}/${pkg}"
  dst="${REPO_ROOT}/src/${pkg}"
  if [[ ! -d "${src}" ]]; then
    echo "[dust3r] expected ${src} to exist after clone — aborting" >&2
    exit 1
  fi
  rm -rf "${dst}"
  mv "${src}" "${dst}"
done

echo "[dust3r] cleaning up build dir"
rm -rf "${BUILD_DIR}"

echo "[dust3r] done — packages at src/{dust3r,croco,dust3r_visloc}"
