#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$REPRO_ROOT/papers/2612.20844"
SESS_NAME="${SESS_NAME:-2612-20844}"
GPU_LIST="${COLAB_GPU_LIST:-A100 G4 L4}"
LOGS_DIR="$PAPER_DIR/logs"
TMP_DIR="$PAPER_DIR/tmp"
mkdir -p "$LOGS_DIR" "$TMP_DIR"

SESS=""
cleanup() {
  if [ -n "$SESS" ]; then
    echo "[cleanup] Stopping Colab session $SESS..."
    colab stop -s "$SESS" || true
  fi
}
trap cleanup EXIT INT TERM

for gpu in $GPU_LIST; do
  if [ "$gpu" = "H100" ]; then
    echo "[error] H100 is forbidden by policy; skipping." >&2
    continue
  fi
  echo "[alloc] Trying Colab GPU=$gpu (session=$SESS_NAME)..."
  if timeout 240 colab new -s "$SESS_NAME" --gpu "$gpu"; then
    SESS="$SESS_NAME"
    echo "[alloc] Acquired GPU=$gpu session=$SESS"
    break
  else
    echo "[alloc] Failed/timed out allocating GPU=$gpu, cleaning up and trying next..."
    colab stop -s "$SESS_NAME" >/dev/null 2>&1 || true
    sleep 3
  fi
done

if [ -z "$SESS" ]; then
  echo "[fatal] Could not allocate any Colab GPU from: $GPU_LIST" >&2
  exit 1
fi

run_ssh() {
  colab ssh -s "$SESS" -- "$@" || { sleep 5; colab ssh -s "$SESS" --force -- "$@"; }
}

echo "[pack] Packing source repo (excluding .git)..."
tar -C "$PAPER_DIR/src" --exclude='.git' -czf "$TMP_DIR/src_repo.tar.gz" .

echo "[upload] Uploading tarball & runner script to /content/..."
colab upload -s "$SESS" "$TMP_DIR/src_repo.tar.gz" /content/src_repo.tar.gz
colab upload -s "$SESS" "$PAPER_DIR/scripts/run_deltasoftmax_colab.py" /content/run_deltasoftmax_colab.py

echo "[setup] Installing environment in background on Colab..."
cat << 'EOF' > "$TMP_DIR/remote_setup.sh"
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/src /content/logs
tar -xzf /content/src_repo.tar.gz -C /content/src
cd /content/src
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv /content/venv --python 3.12
uv pip install --python /content/venv/bin/python --index-strategy unsafe-best-match \
  'torch>=2.6' 'safetensors>=0.4.3' 'huggingface-hub>=0.24.0' \
  'numpy>=1.26.0' 'pytest>=8.0.0' 'matplotlib>=3.8.0' 'accelerate>=1.0.0' flash-linear-attention
uv pip install --python /content/venv/bin/python --index-strategy unsafe-best-match 'transformers==5.3.0'
uv pip uninstall --python /content/venv/bin/python kernels || true
uv pip install --python /content/venv/bin/python --no-deps -e /content/src
/content/venv/bin/python -c "
import inspect, torch, transformers, delta_softmax
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from delta_softmax.qwen35.stateful_gdn import HAS_FLA_GDR
assert 'device' in inspect.signature(Qwen3_5TextRotaryEmbedding.__init__).parameters
print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'HAS_FLA_GDR:', HAS_FLA_GDR, 'gpu:', torch.cuda.get_device_name(0))
"
echo "SETUP_OK" > /content/logs/setup.done
EOF
colab upload -s "$SESS" "$TMP_DIR/remote_setup.sh" /content/remote_setup.sh
run_ssh "mkdir -p /content/logs && nohup bash /content/remote_setup.sh > /content/logs/setup.log 2>&1 </dev/null &"

for i in $(seq 1 60); do
  sleep 10
  STATUS=$(run_ssh "if [ -f /content/logs/setup.done ]; then echo DONE; elif pgrep -f '[r]emote_setup.sh' >/dev/null; then echo RUNNING; else echo FAILED; fi" 2>/dev/null | tr -d '\r' | tail -n 1)
  echo "[poll setup $(date -u +%H:%M:%S)] $STATUS"
  if [ "$STATUS" = "DONE" ]; then
    run_ssh "tail -n 10 /content/logs/setup.log" || true
    break
  elif [ "$STATUS" = "FAILED" ]; then
    run_ssh "tail -n 40 /content/logs/setup.log" || true
    exit 1
  fi
done

echo "[run] Launching Delta-Softmax O1 & O2 in background..."
run_ssh "nohup /content/venv/bin/python /content/run_deltasoftmax_colab.py > /content/logs/run.log 2>&1 </dev/null &"

for i in $(seq 1 240); do
  sleep 30
  STATUS=$(run_ssh "if pgrep -f '[r]un_deltasoftmax_colab.py' >/dev/null; then echo RUNNING; else echo FINISHED; fi" 2>/dev/null | tr -d '\r' | tail -n 1)
  echo "[poll run $(date -u +%H:%M:%S)] $STATUS"
  run_ssh "tail -n 6 /content/logs/run.log" 2>/dev/null || true
  if [ "$STATUS" = "FINISHED" ]; then
    break
  fi
done

echo "[download] Downloading logs & summary..."
run_ssh "tar -C /content/logs -czf /content/logs_bundle.tar.gz ."
colab download -s "$SESS" /content/logs_bundle.tar.gz "$TMP_DIR/logs_bundle.tar.gz"
tar -xzf "$TMP_DIR/logs_bundle.tar.gz" -C "$LOGS_DIR"
ls -la "$LOGS_DIR"
