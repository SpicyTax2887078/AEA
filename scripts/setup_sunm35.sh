#!/usr/bin/env bash
# Installs into this project's pinned Python 3.10 environment.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV_BIN:-/data1/sunm35/.local/bin/uv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/data1/sunm35/.cache/uv}"
export HF_HOME="${HF_HOME:-/data1/sunm35/depot/circle_data/hf_home}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
index="${AEA_PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
if [[ ! -x .venv/bin/python ]]; then "$UV" venv --no-python-downloads --python 3.10 .venv; fi
extra=(--extra-index-url "$index" --index-strategy unsafe-best-match --allow-insecure-host mirrors.aliyun.com)
if [[ "${AEA_TORCH:-cu128}" == "cpu" ]]; then
  "$UV" pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu "${extra[@]}" 'torch==2.9.1'
elif [[ "${AEA_TORCH:-cu128}" == "cu124" ]]; then
  "$UV" pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu124 "${extra[@]}" 'torch==2.4.1+cu124' 'torchvision==0.19.1+cu124'
else
  "$UV" pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 "${extra[@]}" 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128'
fi
"$UV" pip install --python .venv/bin/python --index-url "$index" -r requirements.txt
"$UV" pip install --python .venv/bin/python --index-url "$index" --no-deps -e .
.venv/bin/python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())'
.venv/bin/python -m pytest -q
bash scripts/run_smoke.sh
