#!/bin/bash
# Microsoft Phi-4-mini (3.8B): FinQA base scores, then the finance decision model trained and scored.
set -uo pipefail
cd "$(dirname "$0")"
PHI=microsoft/Phi-4-mini-instruct
[ -f outputs/finqa_phi_base.jsonl ] || uv run python eval_finqa.py none phi_base $PHI | tee outputs/finqa_phi_base_results.txt
[ -f outputs/finqa_test_phi_base.jsonl ] || uv run python eval_test.py none phi_base $PHI | tee outputs/finqa_test_phi_base_results.txt
export DECISION_CONFIG=config/decision_phi.yaml
uv run python decision/evaluate.py none phi_base
uv run python decision/train.py
uv run python decision/evaluate.py outputs/decision_phi_adapter phi_tuned
