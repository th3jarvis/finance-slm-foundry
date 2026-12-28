#!/bin/bash
# Builds FinQA training data, trains the adapter, and scores it on the same dev questions as the base model.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
uv run python prepare_finqa.py
uv run mlx_lm.lora -c config/finqa_lora.yaml 2>&1 | tee outputs/finqa_train.log
uv run python eval_finqa.py outputs/finqa_adapter | tee outputs/finqa_results.txt
