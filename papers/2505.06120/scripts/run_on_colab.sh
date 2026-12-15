#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="${PAPER_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
COLAB="${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
SESS="2505-06120"
GPU="${COLAB_GPU:-T4}"
SRC_TAR="$PAPER_DIR/tmp/lost_in_conv_src.tar.gz"
LOGS="$PAPER_DIR/logs"
mkdir -p "$LOGS" "$PAPER_DIR/tmp"
rm -f "$LOGS/colab_live.log"

cleanup() {
  echo "=== Stopping Colab session $SESS ==="
  "$COLAB" stop -s "$SESS" || true
  echo "=== Usage AFTER ==="
  "$COLAB" usage | tee "$LOGS/colab_usage_after.txt" || true
}
trap cleanup EXIT INT TERM

echo "=== Packaging lost_in_conversation source ==="
tar --exclude='.git' --exclude='__pycache__' --exclude='images' -czf "$SRC_TAR" -C "$PAPER_DIR/src" .
ls -lh "$SRC_TAR"

echo "=== Usage BEFORE ==="
"$COLAB" usage | tee "$LOGS/colab_usage_before.txt"

echo "=== Creating & health-checking Colab $GPU session $SESS ==="
for attempt in 1 2 3 4; do
  "$COLAB" new -s "$SESS" --gpu "$GPU" && \
    "$COLAB" ssh -s "$SESS" -- "echo ssh_ready && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" && break
  echo "Attempt $attempt failed; recycling session..."
  "$COLAB" stop -s "$SESS" || true
  sleep 10
  if [[ "$attempt" -eq 4 ]]; then
    echo "ERROR: could not establish healthy Colab session" >&2
    exit 1
  fi
done

echo "=== Uploading source + script ==="
"$COLAB" upload -s "$SESS" "$SRC_TAR" /content/lost_in_conv_src.tar.gz
"$COLAB" upload -s "$SESS" "$PAPER_DIR/scripts/run_lost_in_conv_colab.py" /content/run_lost_in_conv_colab.py

run_detached_stage() {
  local name="$1"
  local body="$2"
  local sync_remote="${3:-}"
  local sync_local="${4:-}"
  local rjob="/content/stage_${name}.sh"
  local rlog="/content/stage_${name}.log"
  local rrc="/content/stage_${name}.rc"
  local rpid="/content/stage_${name}.pid"
  local tmpf
  tmpf=$(mktemp)
  {
    echo '#!/usr/bin/env bash'
    echo 'set -uo pipefail'
    echo 'echo $$ > "$2"'
    echo '{'
    printf '%s\n' "$body"
    echo '}'
    echo 'rc=$?; echo "$rc" > "$1"; exit "$rc"'
  } > "$tmpf"
  local b64
  b64=$(base64 -w0 "$tmpf")
  rm -f "$tmpf"

  echo "=== Stage (detached): $name ==="
  "$COLAB" ssh -s "$SESS" -- "rm -f $rrc $rpid $rlog && echo '$b64' | base64 -d > $rjob && chmod +x $rjob && (setsid bash $rjob $rrc $rpid > $rlog 2>&1 </dev/null &) && sleep 2 && echo Launched $name pid=\$(cat $rpid 2>/dev/null || echo ?)"

  local polls=0
  local miss=0
  while true; do
    sleep 45
    polls=$((polls + 1))
    local status
    status=$("$COLAB" ssh -s "$SESS" -- "if [ -f $rrc ]; then echo DONE:\$(cat $rrc); elif [ -f $rpid ] && kill -0 \$(cat $rpid) 2>/dev/null; then echo RUNNING; else echo DEAD; fi; tail -n 5 $rlog 2>/dev/null || true" 2>&1) || \
    status=$("$COLAB" ssh -s "$SESS" --force -- "if [ -f $rrc ]; then echo DONE:\$(cat $rrc); elif [ -f $rpid ] && kill -0 \$(cat $rpid) 2>/dev/null; then echo RUNNING; else echo DEAD; fi; tail -n 5 $rlog 2>/dev/null || true" 2>&1) || true
    local first
    first=$(printf '%s\n' "$status" | head -n 1)
    echo "[poll $name $(date -u +%H:%M:%S)] $first" | tee -a "$LOGS/colab_live.log"
    printf '%s\n' "$status" | tail -n +2 | sed 's/^/  /' | tee -a "$LOGS/colab_live.log"
    if [[ "$first" == *"not found"* || "$first" == *"No such session"* ]]; then
      miss=$((miss + 1))
      if [[ "$miss" -ge 3 ]]; then
        echo "Session $SESS lost on Colab; aborting poll loop." >&2
        return 1
      fi
      continue
    fi
    miss=0
    if [[ -n "$sync_remote" && $((polls % 6)) -eq 0 ]]; then
      "$COLAB" download -s "$SESS" "$sync_remote" "$sync_local" >/dev/null 2>&1 || true
    fi
    if [[ "$first" == DONE:* ]]; then
      local rc="${first#DONE:}"
      "$COLAB" download -s "$SESS" "$rlog" "$LOGS/colab_${name}.log" || true
      if [[ -n "$sync_remote" ]]; then
        "$COLAB" download -s "$SESS" "$sync_remote" "$sync_local" || true
      fi
      if [[ "$rc" != "0" ]]; then
        echo "Stage $name FAILED with rc=$rc" >&2
        return "$rc"
      fi
      echo "=== Stage $name finished OK (rc=0) ==="
      return 0
    elif [[ "$first" == DEAD ]]; then
      "$COLAB" download -s "$SESS" "$rlog" "$LOGS/colab_${name}.log" || true
      if [[ -n "$sync_remote" ]]; then
        "$COLAB" download -s "$SESS" "$sync_remote" "$sync_local" || true
      fi
      echo "Stage $name DIED unexpectedly" >&2
      return 1
    fi
  done
}

run_detached_stage setup '
set -e
mkdir -p /content/src /content/work
tar -xzf /content/lost_in_conv_src.tar.gz -C /content/src
command -v uv >/dev/null || pip install -q uv
uv pip install --system --quiet "transformers>=4.45" accelerate bitsandbytes huggingface_hub pymongo tiktoken tqdm pandas sacrebleu nltk sqlparse GitPython
python3 -c "import torch, transformers, bitsandbytes, pymongo; print(\"OK\", torch.__version__, transformers.__version__)"
'

run_detached_stage run '
set -e
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export N_SAMPLES=25
export N_REPEATS=2
export TASKS="math,actions"
python3 /content/run_lost_in_conv_colab.py
' /content/work/lost_in_conv_summary.json "$LOGS/lost_in_conv_summary.json"

echo "=== Downloading results ==="
"$COLAB" download -s "$SESS" /content/work/lost_in_conv_summary.json "$LOGS/lost_in_conv_summary.json" || true
cat "$LOGS/lost_in_conv_summary.json" || true
