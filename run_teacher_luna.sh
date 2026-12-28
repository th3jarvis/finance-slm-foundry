#!/bin/bash
# Distillation from gpt-6-luna: collect worked answers, train, score on dev 100 and test 300,
# and only if the tuned model beats the base model, deploy it on Foundry, score it, and delete it.
set -euo pipefail
cd "$(dirname "$0")"
OPENAI_API_KEY="$(tr -d '\n ' < ~/.secrets/openai_api_key)" uv run python teacher_finqa.py 2>&1 | tee -a outputs/finqa_teacher_luna_gen.log
uv run mlx_lm.lora -c config/finqa_teacher_luna_lora.yaml 2>&1 | tee outputs/finqa_teacher_luna_train.log
uv run python eval_finqa.py outputs/finqa_teacher_luna_adapter teacher_luna | tee outputs/finqa_teacher_luna_results.txt
uv run python eval_test.py outputs/finqa_teacher_luna_adapter teacher_luna | tee outputs/finqa_test_teacher_luna_results.txt
if uv run python beats_base.py; then
  uv run --with "azure-mgmt-cognitiveservices==15.0.0b2" --with azure-identity python foundry_run.py > outputs/foundry_run_teacher_luna.log 2>&1
  tail -6 outputs/foundry_run_teacher_luna.log
else
  echo "did not beat base, no Foundry run"
fi
