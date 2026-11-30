#!/bin/bash
# Build the pinned training environment: one Python 3.12 venv with verl + VeOmni + vLLM 0.34 + this package.
# See docs/environment.md for the reason behind every version.
#
# Prerequisites: Linux x86_64; NVIDIA driver with CUDA 13 support; Python 3.12; a CUDA 13.x toolkit (nvcc)
# on PATH to compile flash-attn; git and curl; access to PyPI, the PyTorch cu130 index and GitHub (or mirrors).
#
# Usage: scripts/build_env.sh <venv_dir> [src_dir]
#   src_dir                where verl is cloned (default <venv_dir>/src)
#   PYTHON                 interpreter to create the venv with (default python3.12)
#   PIP_INDEX_URL          PyPI or a mirror (default https://pypi.org/simple)
#   TORCH_INDEX_URL        PyTorch cu130 index or a mirror (default https://download.pytorch.org/whl/cu130)
#   FLASH_ATTN_CUDA_ARCHS  GPU architecture(s) for flash-attn: 80 (A100, L40S), 90 (H100); default 80
#   MAX_JOBS               parallel nvcc jobs for flash-attn (default 8; each needs ~4-6 GB of RAM)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${1:?usage: scripts/build_env.sh <venv_dir> [src_dir]}
SRC=${2:-$VENV/src}
VERL_COMMIT=8612d0292c38dbe7b104a8c783594f5c57119fa7
VEOMNI_REV=3336c403bc86e68927bbc1259571402333e0facb
PYPI="--index-url ${PIP_INDEX_URL:-https://pypi.org/simple} --extra-index-url ${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
step() { echo "=== [$(date -Is)] $*"; }

step "venv $VENV"
[[ -e $VENV ]] && { echo "$VENV exists; remove it or choose another path"; exit 1; }
"${PYTHON:-python3.12}" -m venv "$VENV"
source "$VENV/bin/activate"
pip install $PYPI --upgrade pip setuptools wheel

step "pinned requirements (versions of verl's uv.lock at $VERL_COMMIT)"
pip install $PYPI -r "$REPO/env/requirements-train.txt"

step "flash-attn 2.8.3 from source (no wheel exists for torch 2.14): -std=c++20, archs ${FLASH_ATTN_CUDA_ARCHS:-80}"
# torch 2.14's headers need C++20 (std::strong_ordering in c10/util/intrusive_ptr.h); flash-attn's setup.py
# hard-codes -std=c++17, so the stock build fails. Patch the flag and build against the installed torch.
BUILD=$(mktemp -d)
url=$(curl -sfL --max-time 60 https://pypi.org/pypi/flash-attn/2.8.3/json | python -c \
      "import json,sys; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'][0])")
curl -sfL --retry 3 -o "$BUILD/flash_attn-2.8.3.tar.gz" "$url"
tar -xzf "$BUILD/flash_attn-2.8.3.tar.gz" -C "$BUILD"
sed -i 's/-std=c++17/-std=c++20/g; s#/std:c++17#/std:c++20#g' "$BUILD/flash_attn-2.8.3/setup.py"
pip install $PYPI ninja
(cd "$BUILD/flash_attn-2.8.3" && FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS:-80} MAX_JOBS=${MAX_JOBS:-8} NVCC_THREADS=2 \
   pip install $PYPI --no-build-isolation --no-deps .)
rm -rf "$BUILD"

step "VeOmni $VEOMNI_REV and verl $VERL_COMMIT (both --no-deps: dependencies come from the pinned requirements)"
pip install $PYPI --no-deps "veomni @ git+https://github.com/ByteDance-Seed/VeOmni.git@$VEOMNI_REV"
mkdir -p "$SRC"
[[ -d $SRC/verl/.git ]] || git clone https://github.com/verl-project/verl.git "$SRC/verl"
git -C "$SRC/verl" checkout -q "$VERL_COMMIT"
pip install $PYPI --no-deps -e "$SRC/verl"

step "this package (editable): makes smoe/dapo_check importable in every process and registers the vLLM plugin"
# Without it vLLM silently routes per token during rollout.
pip install --no-deps --no-build-isolation -e "$REPO"

step "check"
pip check || true   # expected: VeOmni declares datasets<=2.21, verl's lock installs 5.2.0
pip freeze > "$VENV/freeze.txt"
python -c "import torch, vllm, verl, veomni, flash_attn, fla, smoe, dapo_check; print('torch', torch.__version__, '| vllm', vllm.__version__, '| cuda', torch.cuda.is_available())"
echo "done. Next: source $VENV/bin/activate && bash $REPO/dapo/selftest.sh"
