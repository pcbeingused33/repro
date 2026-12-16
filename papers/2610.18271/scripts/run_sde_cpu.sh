#!/usr/bin/env bash
set -uo pipefail
PY=/work/.venv/bin/python
LOGS=/logs
mkdir -p "$LOGS"

echo "=== Versions ===" | tee "$LOGS/env.log"
"$PY" -c "import sys, numpy, scipy, pandas, jax, equinox, diffrax; print(sys.version); print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'jax', jax.__version__, 'equinox', equinox.__version__, 'diffrax', diffrax.__version__)" | tee -a "$LOGS/env.log"

echo "=== O3: pytest tests/ ===" | tee "$LOGS/pytest.log"
"$PY" -m pytest -v /work/tests 2>&1 | tee -a "$LOGS/pytest.log"
echo "PYTEST_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/pytest.log"

echo "=== O2a: reproduce.py tables ===" | tee "$LOGS/o2.log"
"$PY" -B /work/reproduce.py tables --out-dir "$LOGS/repro_tables" 2>&1 | tee -a "$LOGS/o2.log"
echo "TABLES_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/o2.log"

echo "=== O2b: linear_boundary/plot_score_gap.py ===" | tee -a "$LOGS/o2.log"
"$PY" -B /work/experiments/linear_boundary/plot_score_gap.py --out-dir "$LOGS/linear_boundary" 2>&1 | tee -a "$LOGS/o2.log"
echo "LINEAR_BOUNDARY_RC=${PIPESTATUS[0]}" | tee -a "$LOGS/o2.log"

echo "=== O1a: sir_refit_scale/run.py (10,000 reps x 499 refs, seed=2026100702) ===" | tee "$LOGS/o1.log"
"$PY" -B /work/experiments/sir_refit_scale/run.py --out-dir "$LOGS/sir_refit_scale" 2>&1 | tee -a "$LOGS/o1.log"
RUN_RC=${PIPESTATUS[0]}
echo "RUN_RC=$RUN_RC" | tee -a "$LOGS/o1.log"

if [[ "$RUN_RC" -eq 0 ]]; then
  echo "=== O1b: sir_refit_scale/joint_training.py (paired on fresh n0/n64 replicates) ===" | tee -a "$LOGS/o1.log"
  ln -sf "$LOGS/sir_refit_scale/n0_replicates.npz" /work/experiments/sir_refit_scale/results/n0_replicates.npz
  ln -sf "$LOGS/sir_refit_scale/n64_replicates.npz" /work/experiments/sir_refit_scale/results/n64_replicates.npz
  "$PY" -B /work/experiments/sir_refit_scale/joint_training.py --out-dir "$LOGS/sir_joint_training" 2>&1 | tee -a "$LOGS/o1.log"
  JT_RC=${PIPESTATUS[0]}
  rm -f /work/experiments/sir_refit_scale/results/n0_replicates.npz /work/experiments/sir_refit_scale/results/n64_replicates.npz
  echo "JT_RC=$JT_RC" | tee -a "$LOGS/o1.log"
fi

echo "=== ALL DONE ==="
