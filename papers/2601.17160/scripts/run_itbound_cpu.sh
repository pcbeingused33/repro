#!/usr/bin/env bash
set -uo pipefail
PY=/work/.venv/bin/python
LOGS=/logs
mkdir -p "$LOGS/fit-banks" "$LOGS/paper"

echo "=== Versions ===" | tee "$LOGS/env.log"
"$PY" -c "import sys, numpy, pandas, scipy, sklearn, torch, xgboost; print(sys.version); print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__, 'torch', torch.__version__, 'xgboost', xgboost.__version__)" | tee -a "$LOGS/env.log"

if grep -q "^PYTEST_RC=0$" "$LOGS/pytest.log" 2>/dev/null; then
  echo "=== SKIP O2: pytest already passed (PYTEST_RC=0) ==="
else
  echo "=== O2: pytest tests/ ===" | tee "$LOGS/pytest.log"
  "$PY" -m pytest -q /work/tests 2>&1 | tee -a "$LOGS/pytest.log"
  echo "PYTEST_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/pytest.log"
fi

if [[ -f "$LOGS/paper/archived_gaussian_oracle.json" ]] || grep -q "^ORACLE_RC=0$" "$LOGS/o1.log" 2>/dev/null; then
  echo "=== SKIP O1a: oracle already completed ===" | tee -a "$LOGS/o1.log"
else
  echo "=== O1a: run_paper.py oracle ===" | tee "$LOGS/o1.log"
  "$PY" -B /work/reproduction/arxiv_v4/run_paper.py --outdir "$LOGS/paper" oracle 2>&1 | tee -a "$LOGS/o1.log"
  echo "ORACLE_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/o1.log"
fi

echo "=== O1b: run_paired.py --stage archive (2 parallel 1-thread shards = 200 paper fits) ===" | tee -a "$LOGS/o1.log"
# Warm up scratch directory once with 1 case (ihdp rep 0) to avoid concurrent legacy-dir creation race
"$PY" -B /work/reproduction/arxiv_v4/run_paired.py --stage archive --scratch "$LOGS/fit-banks" --design ihdp --rep-start 0 --rep-stop 1 2>&1 | tee -a "$LOGS/o1.log"
"$PY" -B /work/reproduction/arxiv_v4/run_paired.py --stage archive --scratch "$LOGS/fit-banks" --shard 0 --shards 2 >> "$LOGS/shard0.log" 2>&1 &
PID0=$!
"$PY" -B /work/reproduction/arxiv_v4/run_paired.py --stage archive --scratch "$LOGS/fit-banks" --shard 1 --shards 2 >> "$LOGS/shard1.log" 2>&1 &
PID1=$!
wait "$PID0"; RC0=$?
wait "$PID1"; RC1=$?
echo "SHARD0_RC=$RC0 SHARD1_RC=$RC1" | tee -a "$LOGS/o1.log"

echo "=== O1c: run_paper.py collect ===" | tee -a "$LOGS/o1.log"
"$PY" -B /work/reproduction/arxiv_v4/run_paper.py --outdir "$LOGS/paper" collect --archive-workspace "$LOGS/fit-banks" 2>&1 | tee -a "$LOGS/o1.log"
echo "COLLECT_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/o1.log"

echo "=== ALL DONE ==="
