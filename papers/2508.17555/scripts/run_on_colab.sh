#!/usr/bin/env bash
set -euo pipefail

SESS="2508-17555"
PAPER_DIR="${PAPER_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
BUNDLE="$PAPER_DIR/tmp/boltzina_bundle.tar.gz"
LOG_DIR="$PAPER_DIR/logs"
mkdir -p "$LOG_DIR"

cleanup() {
  echo "=== [trap] Stopping Colab session $SESS ==="
  colab stop -s "$SESS" || true
  echo "=== [trap] Usage AFTER ==="
  colab usage | tee "$LOG_DIR/colab_usage_after2.txt" || true
}
trap cleanup EXIT

echo "=== Usage BEFORE ==="
colab usage | tee "$LOG_DIR/colab_usage_before2.txt"

echo "=== Creating Colab L4 session $SESS ==="
colab new -s "$SESS" --gpu L4

echo "=== Uploading bundle ($BUNDLE) ==="
colab upload -s "$SESS" "$BUNDLE" /content/boltzina_bundle.tar.gz

echo "=== Stage 1: Setup env, MAXIT, Boltz-2 weights ==="
colab ssh -s "$SESS" -- bash -lc '
set -euo pipefail
(while sleep 20; do echo "[keepalive $(date -u +%T)]"; done) &
KA_PID=$!
trap "kill $KA_PID 2>/dev/null || true" EXIT
mkdir -p /content/boltzina_repro
tar -xzf /content/boltzina_bundle.tar.gz -C /content/boltzina_repro
cd /content/boltzina_repro/src
command -v uv >/dev/null 2>&1 || pip install -q uv
uv sync --frozen --group dev
apt-get update -qq && apt-get install -y -qq --no-install-recommends csh bison flex gcc-11 g++-11
mkdir -p /tmp/gcc11bin /root/.boltz
ln -sf /usr/bin/gcc-11 /tmp/gcc11bin/gcc
ln -sf /usr/bin/g++-11 /tmp/gcc11bin/g++
PATH="/tmp/gcc11bin:$PATH" uv run boltzina setup --all
echo "SETUP_OK"
' 2>&1 | tee "$LOG_DIR/colab_stage1_setup.log"

echo "=== Stage 2: Assay 588689 (3EVG, 60 lig) + O3 speedup ==="
colab ssh -s "$SESS" -- bash -lc '
set -euo pipefail
(while sleep 20; do echo "[keepalive $(date -u +%T)]"; done) &
KA_PID=$!
trap "kill $KA_PID 2>/dev/null || true" EXIT
export RCSBROOT=/root/.boltzina/maxit-v11.300-prod-src
cd /content/boltzina_repro/src
uv run python -u /content/boltzina_repro/scripts/colab_run_boltzina.py --stage 588689 --n-per-class 30 --batch-size 4
cd /content/boltzina_repro/results
tar -czf /content/res_588689.tar.gz speedup_3evg.json 588689/metrics.json 588689/merged_comparison.csv 588689/boltzina_cycle5.csv 588689/boltzina_cycle1.csv
ls -lh /content/res_588689.tar.gz
' 2>&1 | tee "$LOG_DIR/colab_stage2_588689.log"

colab download -s "$SESS" /content/res_588689.tar.gz "$LOG_DIR/res_588689.tar.gz"
tar -xzf "$LOG_DIR/res_588689.tar.gz" -C "$LOG_DIR"
echo "=== Downloaded 588689 + O3 speedup! ==="

echo "=== Stage 3: Assay 434954-2097 (1J1B, 60 lig) ==="
colab ssh -s "$SESS" -- bash -lc '
set -euo pipefail
(while sleep 20; do echo "[keepalive $(date -u +%T)]"; done) &
KA_PID=$!
trap "kill $KA_PID 2>/dev/null || true" EXIT
export RCSBROOT=/root/.boltzina/maxit-v11.300-prod-src
cd /content/boltzina_repro/src
uv run python -u /content/boltzina_repro/scripts/colab_run_boltzina.py --stage 434954-2097 --n-per-class 30 --batch-size 4
cd /content/boltzina_repro/results
tar -czf /content/res_434954.tar.gz 434954-2097/metrics.json 434954-2097/merged_comparison.csv 434954-2097/boltzina_cycle5.csv 434954-2097/boltzina_cycle1.csv
ls -lh /content/res_434954.tar.gz
' 2>&1 | tee "$LOG_DIR/colab_stage3_434954.log"

colab download -s "$SESS" /content/res_434954.tar.gz "$LOG_DIR/res_434954.tar.gz"
tar -xzf "$LOG_DIR/res_434954.tar.gz" -C "$LOG_DIR"
echo "=== ALL STAGES DONE! ==="
