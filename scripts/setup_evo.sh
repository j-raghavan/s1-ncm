#!/usr/bin/env bash
# Set up the ROCm PyTorch environment for s1-ncm on EVO (AMD Ryzen AI Max+ 395 / Radeon 8060S, gfx1151).
# This is exactly the environment behind the Track A numbers in the README. Run it on EVO.
set -euo pipefail

SLM="${SLM:-$HOME/Workspace/SLM}"
VENV="$SLM/.venv-rocm"

mkdir -p "$SLM/_vendor"
python3 -m venv "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --upgrade pip wheel

# PyTorch for gfx1151 from AMD's nightly wheel index. This wheel bundles its own ROCm runtime, so it
# does not need the system ROCm version to match. It pulls torch, triton and the gfx1151 ROCm libraries.
python -m pip install torch --index-url https://rocm.nightlies.amd.com/v2/gfx1151/

# The rest of the dependencies come from PyPI and must not disturb the ROCm torch above.
python -m pip install numpy omegaconf hydra-core "transformers>=4.51" huggingface_hub regex rouge_score sacrebleu

# Confirm the GPU is visible and a BF16 matmul runs before trusting anything else.
python - <<'PY'
import torch
assert torch.cuda.is_available(), "ROCm torch cannot see the GPU"
print("torch", torch.__version__, "| hip", torch.version.hip, "|", torch.cuda.get_device_name(0))
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul on GPU ok:", tuple((a @ a).shape))
PY

echo
echo "Environment ready at $VENV"
echo "Track A (reproduce NCM Sudoku on AMD):"
echo "  cd $SLM/_vendor && git clone --depth 1 https://github.com/HazyResearch/ncm.git && cd ncm"
echo "  hf download hazyresearch/ncm-checkpoints --include 'sudoku/*' --local-dir artifacts"
echo "  hf download hazyresearch/ncm-datasets --repo-type dataset --include 'sudoku/*' --local-dir data"
echo "  python evaluate.py --config config/eval/sudoku-hard.yaml --checkpoint-dir artifacts/sudoku/hard --data-dir data/sudoku/hard --gpus 0"
