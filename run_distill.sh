#!/bin/bash
# Self-distillation: collects the base model's correct FinQA answers, trains on them, and scores on the same dev questions.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
uv run python distill_finqa.py 2>&1 | tee -a outputs/finqa_distill_gen.log
uv run mlx_lm.lora -c config/finqa_distill_lora.yaml 2>&1 | tee outputs/finqa_distill_train.log
uv run python eval_finqa.py outputs/finqa_distill_adapter distill | tee outputs/finqa_distill_results.txt
