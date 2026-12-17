#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="${PAPER_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
COLAB="${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
SESS="2612-21487"
GPU="${COLAB_GPU:-L4}"
SRC_TAR="$PAPER_DIR/tmp/flex_src.tar.gz"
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

echo "=== Packaging 2612.21487 (FLEx) source ==="
tar --exclude='.git' --exclude='.venv' --exclude='__pycache__' --exclude='media' -czf "$SRC_TAR" -C "$PAPER_DIR/src" .
ls -lh "$SRC_TAR"

echo "=== Usage BEFORE ==="
"$COLAB" usage | tee "$LOGS/colab_usage_before.txt"

echo "=== Creating & health-checking Colab $GPU session $SESS ==="
for attempt in 1 2 3 4; do
  "$COLAB" new -s "$SESS" --gpu "$GPU" && \
    "$COLAB" ssh -s "$SESS" -- "echo ssh_ready && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && df -h /content" && break
  echo "Attempt $attempt failed; recycling session..."
  "$COLAB" stop -s "$SESS" || true
  sleep 10
  if [[ "$attempt" -eq 4 ]]; then
    echo "ERROR: could not establish healthy Colab session" >&2
    exit 1
  fi
done

echo "=== Uploading source + driver ==="
"$COLAB" upload -s "$SESS" "$SRC_TAR" /content/flex_src.tar.gz
"$COLAB" upload -s "$SESS" "$PAPER_DIR/scripts/run_flex_colab.py" /content/run_flex_colab.py
if [[ -s "$LOGS/flex_summary.json" ]]; then
  "$COLAB" upload -s "$SESS" "$LOGS/flex_summary.json" /content/flex_summary_resume.json
fi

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
  local launch_cmd="rm -f $rrc $rpid $rlog && echo '$b64' | base64 -d > $rjob && chmod +x $rjob && (setsid bash $rjob $rrc $rpid > $rlog 2>&1 </dev/null &) && sleep 2 && echo Launched $name pid=\$(cat $rpid 2>/dev/null || echo ?)"
  "$COLAB" ssh -s "$SESS" -- "$launch_cmd" || { sleep 5; "$COLAB" ssh -s "$SESS" --force -- "$launch_cmd"; }

  local polls=0
  local miss=0
  while true; do
    sleep 45
    polls=$((polls + 1))
    local status
    status=$("$COLAB" ssh -s "$SESS" -- "if [ -f $rrc ]; then echo DONE:\$(cat $rrc); elif [ -f $rpid ] && kill -0 \$(cat $rpid) 2>/dev/null; then echo RUNNING; else echo DEAD; fi; tail -n 5 $rlog 2>/dev/null || true" 2>&1) || \
    status=$("$COLAB" ssh -s "$SESS" --force -- "if [ -f $rrc ]; then echo DONE:\$(cat $rrc); elif [ -f $rpid ] && kill -0 \$(cat $rpid) 2>/dev/null; then echo RUNNING; else echo DEAD; fi; tail -n 5 $rlog 2>/dev/null || true" 2>&1) || true
    local first
    first="${status%%$'\n'*}"
    echo "[poll $name $(date -u +%H:%M:%S)] $first" | tee -a "$LOGS/colab_live.log"
    if [[ "$status" == *$'\n'* ]]; then
      printf '%s\n' "${status#*$'\n'}" | sed 's/^/  /' | tee -a "$LOGS/colab_live.log"
    fi
    if [[ "$first" == *"not found"* || "$first" == *"No such session"* ]]; then
      miss=$((miss + 1))
      if [[ "$miss" -ge 3 ]]; then
        echo "Session $SESS lost on Colab; aborting poll loop." >&2
        return 1
      fi
      continue
    fi
    miss=0
    if [[ -n "$sync_remote" && $((polls % 4)) -eq 0 ]]; then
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
tar -xzf /content/flex_src.tar.gz -C /content/src
[ -f /content/flex_summary_resume.json ] && mv -f /content/flex_summary_resume.json /content/work/flex_summary.json
command -v uv >/dev/null || pip install -q uv
uv venv --python 3.11 /content/src/venv
uv pip install --python /content/src/venv/bin/python --quiet -r /content/src/requirements.txt ninja

# Clone IFBench at exact pinned revision from setup_benchmarks.sh (1091c4c3) + install its grader deps
git clone --quiet https://github.com/allenai/IFBench.git /content/src/IFBench
git -C /content/src/IFBench checkout --quiet 1091c4c3de6c1f6ed12c012ed68f11ea450b0117
if [ -f /content/src/IFBench/requirements.txt ]; then
  uv pip install --python /content/src/venv/bin/python --quiet -r /content/src/IFBench/requirements.txt
fi
# Ensure nltk punkt/punkt_tab if IFBench needs them
/content/src/venv/bin/python -c "import nltk; nltk.download(\"punkt\", quiet=True); nltk.download(\"punkt_tab\", quiet=True)" 2>/dev/null || true

export FLEX_ROOT=/content/src
export IFBENCH_DIR=/content/src/IFBench
cd /content/src
source /content/src/scripts/launch/activate_env.sh --check
/content/src/venv/bin/python scripts/data_prep/prep_ifbench.py
/content/src/venv/bin/python scripts/data_prep/build_evals.py
wc -l /content/src/data/*.jsonl
'

run_detached_stage run '
set -e
export PYTHONUNBUFFERED=1
export PATH="/content/src/venv/bin:$PATH"
/content/src/venv/bin/python /content/run_flex_colab.py
' /content/work/flex_summary.json "$LOGS/flex_summary.json"

echo "=== Downloading final results ==="
"$COLAB" download -s "$SESS" /content/work/flex_summary.json "$LOGS/flex_summary.json" || true
cat "$LOGS/flex_summary.json" || true
