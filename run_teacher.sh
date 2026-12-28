#!/bin/bash
# Distillation from gpt-5.4-mini: collect worked answers, train, score on dev 100 and test 300,
# and only if the tuned model beats the base model, deploy it on Foundry, score it, and delete it.
set -euo pipefail
cd "$(dirname "$0")"
OPENAI_API_KEY="$(tr -d '\n ' < ~/.secrets/openai_api_key)" uv run python teacher_finqa.py 2>&1 | tee -a outputs/finqa_teacher_gen.log
uv run mlx_lm.lora -c config/finqa_teacher_lora.yaml 2>&1 | tee outputs/finqa_teacher_train.log
uv run python eval_finqa.py outputs/finqa_teacher_adapter teacher | tee outputs/finqa_teacher_results.txt
uv run python eval_test.py outputs/finqa_teacher_adapter teacher | tee outputs/finqa_test_teacher_results.txt
if uv run python beats_base.py; then
  uv run --with "azure-mgmt-cognitiveservices==15.0.0b2" --with azure-identity python foundry_run.py > outputs/foundry_run_teacher.log 2>&1
  tail -6 outputs/foundry_run_teacher.log
else
  echo "did not beat base, no Foundry run"
fi
