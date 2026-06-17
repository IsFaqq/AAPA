#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

TORCH_CU128_INDEX="https://download.pytorch.org/whl/cu128"
MEGATRON_DIR="${AAPA_MEGATRON_DIR:-${PROJECT_ROOT}/third_party/Megatron-LM}"

python -m pip install vllm \
  -i https://pypi.org/simple \
  --extra-index-url "${TORCH_CU128_INDEX}"

python -m pip install \
  accelerate datasets peft hf-transfer pyarrow tensordict torchdata omegaconf \
  "ray[default]" \
  codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
  pytest py-spy pre-commit ruff tensorboard nvidia-ml-py fastapi optree pydantic onnxscript \
  langdetect immutabledict nltk \
  -i https://pypi.org/simple

if [[ ! -d "${MEGATRON_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${MEGATRON_DIR}")"
  git clone --depth 1 --branch core_v0.16.0 https://github.com/NVIDIA/Megatron-LM.git "${MEGATRON_DIR}"
fi
python -m pip install -e "${MEGATRON_DIR}"

python -m pip install --upgrade transformers -i https://pypi.org/simple
python -m pip install flash-linear-attention -i https://pypi.org/simple
python -m pip install -U git+https://github.com/ISEEKYAN/mbridge.git
python -m pip install "transformer-engine[pytorch]" -i https://pypi.org/simple

python -m pip install -e "${PROJECT_ROOT}/verl" --no-deps
