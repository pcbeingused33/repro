#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$REPRO_ROOT/papers/2612.19433"
CAJA="$REPRO_ROOT/bin/caja"

mkdir -p "$PAPER_DIR/logs" "$PAPER_DIR/tmp"

echo "[1/3] Creating Python 3.11 venv & installing inference + evaluator deps inside bin/caja --red..."
"$CAJA" "$PAPER_DIR" --red --hilos 4 --mem 8G -- bash -lc "
set -euo pipefail
cd /work
if [ ! -x .venv/bin/python ]; then
  uv venv .venv --python 3.11
fi
uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  'torch>=2.7' 'transformers==5.22.2' 'safetensors>=0.4' 'numpy>=2.0' \
  'pillow>=10' 'opencv-python-headless' 'huggingface-hub>=1,<3' \
  'pyarrow>=16' 'PyYAML>=6' 'shapely>=2,<3' 'jieba==0.42.1' \
  'nltk==3.10.4' 'rapidfuzz>=3.10,<4'
.venv/bin/python -c 'import torch, transformers, cv2, shapely, rapidfuzz; print(\"torch:\", torch.__version__, \"transformers:\", transformers.__version__)'
"

echo "[2/3] Downloading OpenOCRv2-Eval (ICDAR Series + CC-OCR) & HF weights inside bin/caja --red..."
"$CAJA" "$PAPER_DIR" --red --hilos 2 --mem 8G --tiempo 3600 -- bash -lc "
set -euo pipefail
/work/.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from transformers import AutoModel
import subprocess, sys

print('[prefetch] Downloading OpenOCRv2-Eval scripts & protocols...', flush=True)
snapshot_download(
    'Yesianrohn/OpenOCRv2-Eval',
    repo_type='dataset',
    allow_patterns=['evaluation/*', 'protocols/*'],
    local_dir='/tmp/OpenOCRv2-Eval',
)
print('[prefetch] Restoring & SHA-256 verifying icdar_series and cc_ocr...', flush=True)
subprocess.run(
    [
        sys.executable,
        '/tmp/OpenOCRv2-Eval/evaluation/preparation/download.py',
        '--data-root', '/tmp/OpenOCRv2-Eval/benchmarks',
        '--benchmark', 'icdar_series',
        '--benchmark', 'cc_ocr',
    ],
    cwd='/tmp/OpenOCRv2-Eval',
    check=True,
)
print('[prefetch] Downloading Yesianrohn/OpenOCRv2 (det, rec_ar, rec_ctc)...', flush=True)
for sub in ('det', 'rec_ctc', 'rec_ar'):
    AutoModel.from_pretrained('Yesianrohn/OpenOCRv2', subfolder=sub, trust_remote_code=True)
    print(f'  cached {sub}', flush=True)
print('[prefetch] Done.', flush=True)
PY
"

echo "[3/3] Running offline GPU inference & official evaluation inside bin/caja --gpu..."
"$CAJA" "$PAPER_DIR" --gpu --hilos 2 --mem 10G --tiempo 14400 -- bash -lc "
set -euo pipefail
export HF_HUB_OFFLINE=1
/work/.venv/bin/python /scripts/run_openocrv2_local.py --variants ctc,ar
"
