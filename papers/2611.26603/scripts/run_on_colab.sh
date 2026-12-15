#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="/home/owner/projects/repro/papers/2611.26603"
LOGS="$PAPER_DIR/logs"
TMP="$PAPER_DIR/tmp"
SESS="2611-26603"
GPU="${COLAB_GPU:-T4}"
COLAB="/home/owner/.local/bin/colab"
mkdir -p "$LOGS" "$TMP"

cleanup() {
  local rc=$?
  echo "=== [trap] exit_code=$rc stopping Colab session $SESS ==="
  "$COLAB" stop -s "$SESS" || true
  echo "=== [trap] Usage AFTER ==="
  "$COLAB" usage | tee "$LOGS/colab_usage_after.txt" || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== Packaging Apple Depth Pro 2 source ==="
tar --exclude='.git' --exclude='__pycache__' --exclude='assets' -czf "$TMP/depthpro2_src.tar.gz" -C "$PAPER_DIR/src" .
ls -lh "$TMP/depthpro2_src.tar.gz"

echo "=== Usage BEFORE ==="
"$COLAB" usage | tee "$LOGS/colab_usage_before.txt"

ssh_run() {
  "$COLAB" ssh -s "$SESS" -- "$@" 2>&1 || "$COLAB" ssh --force -s "$SESS" -- "$@" 2>&1
}

echo "=== Creating & health-checking Colab $GPU session $SESS ==="
CREATED=0
for attempt in 1 2 3 4 5; do
  if "$COLAB" new -s "$SESS" --gpu "$GPU"; then
    sleep 5
    if "$COLAB" ssh -s "$SESS" -- "echo ssh_ready" 2>&1 | grep -q "ssh_ready"; then
      CREATED=1
      break
    fi
    echo "Allocated runtime failed SSH healthcheck (attempt $attempt); recycling..."
    "$COLAB" stop -s "$SESS" || true
  fi
  echo "Allocation attempt $attempt failed; waiting 20s..."
  sleep 20
done
if [[ "$CREATED" != "1" ]]; then
  echo "ERROR: Could not allocate healthy Colab $GPU after 5 attempts." >&2
  exit 1
fi

echo "=== Uploading source + script ==="
"$COLAB" upload -s "$SESS" "$TMP/depthpro2_src.tar.gz" /content/depthpro2_src.tar.gz || (
  base64 -w0 "$TMP/depthpro2_src.tar.gz" | "$COLAB" ssh -s "$SESS" -- "base64 -d > /content/depthpro2_src.tar.gz"
)
"$COLAB" upload -s "$SESS" "$PAPER_DIR/scripts/run_depthpro2_colab.py" /content/run_depthpro2_colab.py || (
  base64 -w0 "$PAPER_DIR/scripts/run_depthpro2_colab.py" | "$COLAB" ssh -s "$SESS" -- "base64 -d > /content/run_depthpro2_colab.py"
)

run_detached() {
  local tag="$1"
  local cmd="$2"
  echo "=== Stage (detached): $tag ==="
  local rlog="/content/stage_${tag}.log"
  local rrc="/content/stage_${tag}.rc"
  local rpid="/content/stage_${tag}.pid"
  local rjob="/content/job_${tag}.sh"
  local tmpjob
  tmpjob=$(mktemp)
  {
    printf '%s\n' '#!/usr/bin/env bash' 'set -o pipefail' 'echo $$ > "$2"'
    printf '%s\n' "$cmd"
    printf '%s\n' 'rc=$?' 'echo "$rc" > "$1"' 'exit "$rc"'
  } > "$tmpjob"
  local job_b64
  job_b64=$(base64 -w0 "$tmpjob")
  rm -f "$tmpjob"
  ssh_run bash -lc "rm -f $rrc $rpid $rlog $rjob && echo $job_b64 | base64 -d > $rjob && chmod +x $rjob && (setsid bash $rjob $rrc $rpid > $rlog 2>&1 </dev/null &) && sleep 2 && echo Launched $tag pid=\$(cat $rpid)"
  while true; do
    sleep 45
    local status
    status=$(ssh_run bash -lc "
if [[ -f \"$rrc\" ]]; then
  echo DONE:\$(cat \"$rrc\")
elif [[ -f \"$rpid\" ]] && kill -0 \$(cat \"$rpid\") 2>/dev/null; then
  echo RUNNING
  tail -n 3 \"$rlog\" 2>/dev/null | tr '\r' '\n' | tail -n 3 || true
else
  echo DEAD
  tail -n 10 \"$rlog\" 2>/dev/null || true
fi
" || echo "SSH_RETRY")
    echo "[poll $tag $(date -u +%H:%M:%S)] $(echo "$status" | head -n 1)"
    echo "$status" | tail -n +2 | sed 's/^/  /'
    if echo "$status" | grep -q "^DONE:"; then
      local code
      code=$(echo "$status" | grep "^DONE:" | head -n 1 | cut -d: -f2 | tr -d '[:space:]')
      "$COLAB" download -s "$SESS" "$rlog" "$LOGS/colab_${tag}.log" || true
      if [[ "$code" != "0" ]]; then
        echo "ERROR: Stage $tag exited with code $code" >&2
        tail -n 30 "$LOGS/colab_${tag}.log" || true
        return "$code"
      fi
      echo "=== Stage $tag finished OK (rc=0) ==="
      return 0
    elif echo "$status" | grep -q "^DEAD"; then
      "$COLAB" download -s "$SESS" "$rlog" "$LOGS/colab_${tag}.log" || true
      echo "ERROR: Stage $tag died without rc file" >&2
      return 1
    fi
  done
}

run_detached setup "mkdir -p /content/depthpro2_src && tar -xzf /content/depthpro2_src.tar.gz -C /content/depthpro2_src && rm -f /content/depthpro2_src.tar.gz && python3 -u /content/run_depthpro2_colab.py --stage setup"
run_detached run "python3 -u /content/run_depthpro2_colab.py --stage run"

echo "=== Downloading summary ==="
"$COLAB" download -s "$SESS" /content/work/out/depthpro2_summary.json "$LOGS/depthpro2_summary.json"

echo "=== ALL DONE! ==="
