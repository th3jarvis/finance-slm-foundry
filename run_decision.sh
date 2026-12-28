#!/bin/bash
# Finance decision model: score the base 0.8B, train it on the soft labels, score it again.
set -euo pipefail
cd "$(dirname "$0")"
[ -f outputs/decision_eval_base.json ] || uv run python decision/evaluate.py none base | tee -a outputs/decision_run.log
uv run python decision/train.py 2>&1 | tee -a outputs/decision_run.log
uv run python decision/evaluate.py outputs/decision_adapter tuned | tee -a outputs/decision_run.log
