# finance-slm-foundry

Small language models for finance, trained locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx) and deployed on Microsoft Foundry with bring-your-own-weights. Two tracks live here:

1. **Finance decision model.** A Qwen3.5-0.8B model that reads a finance record (card transaction, supplier invoice, expense claim or earnings update) and answers typed questions as a probability over fixed options.
2. **FinQA reasoning.** Attempts to beat Qwen3.5-4B on [FinQA](https://github.com/czyssrs/FinQA) numerical questions with fine-tuning, self-distillation, teacher distillation and on-policy distillation.

Every number below comes from the files in [`results/`](results/).

## Decision model

The data is synthetic: a teacher model (`gpt-6-luna`) writes varied records for four workflows, then three independent annotation passes per record are pooled into soft labels, so the student learns where analysts would disagree. 1,600 training records and 400 test records, 1,600 test questions in all. The student sees lettered options and is scored on the next-token distribution over those letters, trained with soft-label cross-entropy (LoRA rank 16 on 16 layers).

| Model | Size | Question accuracy | Whole-record accuracy | ECE |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B base | 0.8B | 45.5% | 2.0% | 0.096 |
| **Qwen3.5-0.8B tuned** | 0.8B | **81.7%** | **47.8%** | **0.026** |
| Phi-4-mini-instruct base | 3.8B | 55.0% | 15.8% | 0.157 |
| Phi-4-mini-instruct tuned | 3.8B | 81.6% | 49.8% | 0.028 |

Per workflow, the tuned 0.8B model scores 87% on card transactions, 77% on supplier invoices, 82% on expense claims and 80% on earnings updates. The tuned adapters are published at [bha6kar/Qwen3.5-0.8B-finance-decision](https://huggingface.co/bha6kar/Qwen3.5-0.8B-finance-decision) and [bha6kar/Phi-4-mini-finance-decision](https://huggingface.co/bha6kar/Phi-4-mini-finance-decision).

### Deployed on Microsoft Foundry

The tuned Qwen3.5-0.8B model was merged, registered on Microsoft Foundry with bring-your-own-weights, deployed on managed compute (one A100 80GB) and asked all 1,600 test questions through the live endpoint, reading the option probabilities from the returned log-probabilities. It scored **81.6% question accuracy** (81.7% locally), 47.3% whole-record accuracy (47.8% locally) and an ECE of 0.016, with a median of 0.17 s per request. The deployment and model version were deleted afterwards. Soft loss is not comparable with the local figure, because options outside the 20 returned log-probabilities count as zero. See [`results/foundry_results_decision_qwen.txt`](results/foundry_results_decision_qwen.txt). Phi-4-mini is not in Foundry's catalogue of base models for bring-your-own-weights, so that adapter is published on Hugging Face only.

The idea of a small typed-decision model with soft labels was inspired by [mrm8488/Qwen3.5-0.8B-ft-decision-8k](https://huggingface.co/mrm8488/Qwen3.5-0.8B-ft-decision-8k); the data, workflows and training code here are separate.

## FinQA

Scored on the first 100 dev questions and the first 300 test questions, thinking off, up to 400 new tokens, a 1% relative tolerance. The bar is the base Qwen3.5-4B.

| Model | Dev /100 | Test /300 | Total /400 |
| --- | --- | --- | --- |
| **Qwen3.5-4B base** | 72 | 217 | **289** |
| 4B, self-distilled (round 2) | 72 | 209 | 281 |
| 4B, self-distilled (round 1) | 69 | 208 | 277 |
| 4B, distilled from `gpt-6-luna` answers | 64 | 190 | 254 |
| Phi-4-mini-instruct base | 57 | 178 | 235 |
| Qwen3.5-0.8B base | 58 | 145 | 203 |
| 0.8B, distilled from `gpt-6-luna` answers | 15 | 60 | 75 |
| 4B, first supervised fine-tune | 37 | | |
| 0.8B, single-turn ATOD from the 4B base | 11 | | |

Nothing beat the base model. What the failures taught:

- **Teacher distillation copies style, not skill.** The teacher's visible answers were short (median about 150 characters against about 630 for the student), so the students learnt to drop their working and lost accuracy.
- **Self-distillation holds level but does not climb.** Training on the base model's own correct answers stays within a few points of base.
- **On-policy distillation needs a small learning rate.** The ATOD run ([arXiv 2606.27814](https://arxiv.org/abs/2606.27814)), with the 0.8B sampling and the 4B scoring every token plus a correctness reward, collapsed within seven steps at a learning rate of 2e-5, twenty times the paper's.

Two 4B fine-tunes were deployed on Microsoft Foundry managed compute (A100 80GB), answered the dev questions from the live endpoint and were deleted afterwards: the first supervised fine-tune scored 30/100 (37 locally) and the first self-distilled model 49/100 (69 locally), see [`results/foundry_results.txt`](results/foundry_results.txt) and [`results/foundry_results_distill.txt`](results/foundry_results_distill.txt). The endpoint served with thinking on, and 24 of the self-distilled model's endpoint answers had no parsable number.

## Training Qwen3.5 on a Mac

Qwen3.5 mixes full attention with gated delta (linear attention) layers. The fused Metal kernel for those layers has no backward pass, so training must call `model.train()`, which switches them to a per-token loop. That loop stores every per-token state, so memory and time grow sharply with batch size: one 0.8B step on about 300 tokens took 1.6 s at batch 1 and 112 s at batch 8. Train at batch 1 with gradient accumulation, and evaluate the accumulated gradients after every example so the lazy graphs do not pile up. Keep the learning rate at or below 2e-5 for supervised training at that batch size: 1e-4 made the decision model worse than base.

## Layout

| Path | What it does |
| --- | --- |
| `decision/generate.py` | Builds the synthetic decision dataset with cached teacher calls |
| `decision/train.py` | LoRA training with soft-label loss on the option letters |
| `decision/evaluate.py` | Accuracy, whole-record accuracy, ECE and soft loss |
| `prepare_finqa.py`, `eval_finqa.py`, `eval_test.py`, `finqa_scoring.py` | FinQA data and scoring |
| `distill_finqa.py`, `teacher_finqa.py` | Self-distillation and teacher distillation data |
| `atod_mlx.py`, `grpo_mlx.py` | On-policy distillation and GRPO in MLX |
| `grpo/train_grpo.py` | GRPO with TRL and vLLM for a single A100 |
| `foundry_run.py` | Merge, register, deploy on Foundry, score the live endpoint (FinQA or decision), delete |
| `config/` | All settings |

## Running it

```bash
uv sync
uv run python decision/train.py
uv run python decision/evaluate.py outputs/decision_adapter tuned
```

`decision/generate.py` needs `OPENAI_API_KEY`. `foundry_run.py` needs `uv sync --extra azure`, an Azure CLI login, `AZURE_SUBSCRIPTION_ID` and optionally `AZURE_RESOURCE_GROUP`, with `FOUNDRY_CONFIG=config/foundry_decision.yaml` for the decision model; it creates billable resources and deletes them at the end.

## Licence

MIT. Base models keep their own licences: Qwen3.5 under Apache 2.0, Phi-4-mini under MIT.
