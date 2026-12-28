#!/bin/bash
# Prepares data, trains, merges and scores base against tuned.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
BASE=$(awk '/^base_model:/{print $2}' config/trial.yaml)
MLX=$(awk '/^mlx_model:/{print $2}' config/trial.yaml)
uv sync
[ -f data/train.jsonl ] || uv run python prepare.py
uv run python tokenize_eval.py
uv run mlx_lm.lora -c config/lora.yaml 2>&1 | tee outputs/train.log
uv run python eval_mlx.py "$MLX" | tee outputs/results.txt
uv run python eval_mlx.py "$MLX" outputs/adapter | tee -a outputs/results.txt
uv run python merge.py "$BASE" outputs/adapter outputs/merged
uv run python eval_hf.py "$BASE" | tee -a outputs/results.txt
uv run python eval_hf.py outputs/merged | tee -a outputs/results.txt
echo "Finished. Results:"
cat outputs/results.txt
