#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$REPRO_ROOT/papers/2612.25075"
CAJA="$REPRO_ROOT/bin/caja"
BACKBONES="${BACKBONES:-theta-200M,theta-1B}"

mkdir -p "$PAPER_DIR/logs" "$PAPER_DIR/tmp/data"

echo "[1/3] Creating venv & installing dependencies inside bin/caja --red..."
"$CAJA" "$PAPER_DIR" --red --hilos 4 --mem 8G -- bash -lc "
set -euo pipefail
cd /work
if [ ! -x .venv/bin/python ]; then
  uv venv .venv --python 3.12
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  'torch>=2.7' torchvision timm 'transformers>=4.45' 'diffusers>=0.30' \
  'huggingface-hub>=0.24' 'safetensors>=0.4' pytest pyarrow
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
.venv/bin/python -c 'import torch, theta, timm, torchvision; print(\"torch:\", torch.__version__, \"cuda:\", torch.version.cuda)'
"

echo "[2/3] Prefetching CIFAR-10/100, eval zoo checkpoints, and Theta weights inside bin/caja --red..."
"$CAJA" "$PAPER_DIR" --red --hilos 2 --mem 8G -- bash -lc "
set -euo pipefail
/work/.venv/bin/python /scripts/run_theta_local.py --phase prefetch --backbones '$BACKBONES'
"

echo "[3/3] Running offline pytest + Table 4 eval on local GPU inside bin/caja --gpu..."
"$CAJA" "$PAPER_DIR" --gpu --hilos 2 --mem 10G --tiempo 7200 -- bash -lc "
set -euo pipefail
export HF_HUB_OFFLINE=1
/work/.venv/bin/python /scripts/run_theta_local.py --phase eval --backbones '$BACKBONES' --steps 10
"
