#!/bin/bash
# Second self-distillation round: more questions, sampled retries on the ones the base model misses,
# then scores on the 100 dev questions and on 300 held-out test questions for both base and tuned.
set -euo pipefail
cd "$(dirname "$0")"
uv run python distill_finqa.py 2>&1 | tee -a outputs/finqa_distill_v2_gen.log
uv run mlx_lm.lora -c config/finqa_distill_v2_lora.yaml 2>&1 | tee outputs/finqa_distill_v2_train.log
uv run python eval_finqa.py outputs/finqa_distill_v2_adapter distill_v2 | tee outputs/finqa_distill_v2_results.txt
[ -f outputs/finqa_test_base.jsonl ] || uv run python eval_test.py | tee outputs/finqa_test_base_results.txt
uv run python eval_test.py outputs/finqa_distill_adapter distill | tee outputs/finqa_test_distill_results.txt
uv run python eval_test.py outputs/finqa_distill_v2_adapter distill_v2 | tee outputs/finqa_test_distill_v2_results.txt
