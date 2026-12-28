#!/bin/bash
# Overnight queue: Qwen3.5-0.8B decision model, Phi-4-mini, then single-turn ATOD (4B teacher, 0.8B student) on FinQA.
# The 4B GRPO run moves to the A100: one batch-1 backward pass through Qwen3.5's gated delta layers is too slow on the Mac.
cd "$(dirname "$0")"
SMALL=mlx-community/Qwen3.5-0.8B-bf16
./run_decision.sh >> outputs/decision_run.log 2>&1 || echo "decision failed"
./run_phi.sh >> outputs/phi_run.log 2>&1 || echo "phi failed"
uv run python atod_mlx.py >> outputs/finqa_atod_run.log 2>&1 || echo "atod failed"
uv run python eval_finqa.py outputs/finqa_atod_adapter atod $SMALL > outputs/finqa_atod_results.txt 2>&1
uv run python eval_test.py outputs/finqa_atod_adapter atod $SMALL > outputs/finqa_test_atod_results.txt 2>&1
echo "queue done"
