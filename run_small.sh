#!/bin/bash
# Qwen3.5-0.8B: score the base model, train it on the same gpt-6-luna answers as the 4B, and score it again.
set -euo pipefail
cd "$(dirname "$0")"
SMALL=mlx-community/Qwen3.5-0.8B-bf16
[ -f outputs/finqa_small_base.jsonl ] || uv run python eval_finqa.py none small_base $SMALL | tee outputs/finqa_small_base_results.txt
[ -f outputs/finqa_test_small_base.jsonl ] || uv run python eval_test.py none small_base $SMALL | tee outputs/finqa_test_small_base_results.txt
uv run mlx_lm.lora -c config/finqa_small_luna_lora.yaml 2>&1 | tee outputs/finqa_small_luna_train.log
uv run python eval_finqa.py outputs/finqa_small_luna_adapter small_luna $SMALL | tee outputs/finqa_small_luna_results.txt
uv run python eval_test.py outputs/finqa_small_luna_adapter small_luna $SMALL | tee outputs/finqa_test_small_luna_results.txt
