#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python -m pip install --upgrade pip

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

uv python install 3.12.10
uv venv --python 3.12.10 --seed .venv

source .venv/bin/activate

export TRITON_HOME="${PWD}/.triton_home"
export TRITON_CACHE_DIR="${PWD}/.triton_cache"
mkdir -p "${TRITON_HOME}" "${TRITON_CACHE_DIR}"

uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-colab-kaggle.txt
uv pip install -e ".[train,dev]"

python gpu_smoke_test.py --strict-triton37

