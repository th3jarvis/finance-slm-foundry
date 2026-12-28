#!/bin/bash
# Local GRPO from the base model, then the same dev 100 and test 300 scoring as every other adapter.
set -euo pipefail
cd "$(dirname "$0")"
./run_small.sh >> outputs/finqa_small_run.log 2>&1 || echo "0.8B FinQA run failed, carrying on"
until [ -f data/decision/test.jsonl ]; do sleep 60; done
./run_decision.sh >> outputs/decision_run.log 2>&1 || echo "decision run failed, carrying on"
uv run python grpo_mlx.py 2>&1 | tee -a outputs/finqa_grpo_run.log
uv run python eval_finqa.py outputs/finqa_grpo_adapter grpo | tee outputs/finqa_grpo_results.txt
uv run python eval_test.py outputs/finqa_grpo_adapter grpo | tee outputs/finqa_test_grpo_results.txt
