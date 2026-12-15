#!/usr/bin/env bash
set -uo pipefail
PY="/work/.venv/bin/python"
export PYTHONUNBUFFERED=1
cd /work

echo "=== [1/3] pytest ==="
"$PY" -m pytest -q | tee /logs/pytest.log
RC_TEST=${PIPESTATUS[0]}
echo "PYTEST_RC=$RC_TEST"

echo "=== [2/3] python run.py --jobs 2 --out /logs/run_quick ==="
"$PY" run.py --jobs 2 --out /logs/run_quick | tee /logs/run_quick.log
RC_RUN=${PIPESTATUS[0]}
echo "RUN_QUICK_RC=$RC_RUN"

echo "=== [3/3] python corpus/run_corpus.py ==="
"$PY" corpus/run_corpus.py --out /logs/corpus_results.json 2>&1 | tee /logs/corpus.log
RC_CORPUS=${PIPESTATUS[0]}
echo "CORPUS_RC=$RC_CORPUS"

echo "ALL_DONE rc_test=$RC_TEST rc_run=$RC_RUN rc_corpus=$RC_CORPUS"
