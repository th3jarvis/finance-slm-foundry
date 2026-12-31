<div align="center">

<h1>Small finance language models on Microsoft Foundry</h1>

<p><b>Three Qwen3.5-0.8B models for finance work, trained on a Mac with MLX or on one rented GPU, then served on Microsoft Foundry with bring-your-own-weights and scored from the live endpoint.</b></p>

<p>
  <a href="https://medium.com/data-science-collective/i-fine-tuned-a-0-8b-model-to-catch-forged-receipts-and-deployed-it-on-microsoft-foundry-39a74cd4546d"><img src="https://img.shields.io/badge/Medium-forgery%20write--up-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium: forgery write-up"></a>
  <a href="https://medium.com/data-science-collective/a-0-8b-model-that-answers-finance-questions-with-honest-probabilities-on-microsoft-foundry-b91a42543bd1"><img src="https://img.shields.io/badge/Medium-decision%20write--up-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium: decision write-up"></a>
  <a href="https://huggingface.co/bha6kar"><img src="https://img.shields.io/badge/Hugging%20Face-models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face: models"></a>
  <a href="results/"><img src="https://img.shields.io/badge/Results-every%20number-257de0?style=for-the-badge" alt="Results: every number"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="python: 3.12"></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/MLX-Apple%20Silicon-000000?style=flat-square&logo=apple&logoColor=white" alt="MLX: Apple Silicon"></a>
  <a href="#running-it"><img src="https://img.shields.io/badge/Microsoft%20Foundry-BYOW-0078D4?style=flat-square" alt="Microsoft Foundry: BYOW"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/deps-uv-DE5FE9?style=flat-square&logo=uv&logoColor=white" alt="deps: uv"></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-tests-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="CI: tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-yellow?style=flat-square" alt="licence: MIT"></a>
</p>

</div>

<p align="center"><img src="assets/banner.png" width="100%" alt="finance-slm-foundry banner"></p>

Small language models for finance, trained locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx) or on a rented GPU, and deployed on Microsoft Foundry with bring-your-own-weights. Three tracks live here:

1. **Finance decision model.** A Qwen3.5-0.8B model that reads a finance record (card transaction, supplier invoice, expense claim or earnings update) and answers typed questions as a probability over fixed options.
2. **FinQA reasoning.** Attempts to beat Qwen3.5-4B on [FinQA](https://github.com/czyssrs/FinQA) numerical questions with fine-tuning, self-distillation, teacher distillation and on-policy distillation.
3. **Document forgery detection.** A Qwen3.5-0.8B vision model that says whether text on a scanned receipt, invoice or form has been altered with an AI image editor.

Every number below comes from the files in [`results/`](results/).

- **Three models, all served on Microsoft Foundry.** Each was merged, registered with bring-your-own-weights, deployed on managed compute (A100 80GB), scored from the live endpoint and then deleted.
- **Document forgery detection.** Macro AUC 0.966 on 5,985 DocTwin test pages against 0.511 for the untrained model; the Foundry endpoint gave 0.968, the same as the local run on those 1,627 pages.
- **Typed finance decisions.** 81.7% question accuracy with an ECE of 0.026, level with the 3.8B Phi-4-mini (81.6%); 81.6% from the live endpoint.
- **FinQA arithmetic.** GRPO took the 0.8B model from 203 to 240 of 400, on-policy distillation from Qwen3.5-9B to 244 (247 from the endpoint). Nothing beat the Qwen3.5-4B base at 289.
- **Honest about failures.** A silent no-op LoRA merge, teacher distillation that copied style rather than skill, and an on-policy run that collapsed are all written up below.

## Architecture

```mermaid
flowchart LR
    A["Data<br>synthetic finance records<br>DocTwin page tiles<br>FinQA questions"]:::data --> B["Train<br>MLX LoRA on a Mac<br>GRPO / ATOD on one A100"]:::train
    B --> C["Score locally<br>results/"]:::score
    B --> D["Merge LoRA into weights<br>fail on any unmatched module"]:::train
    D --> E["Register on Microsoft Foundry<br>bring-your-own-weights"]:::azure
    E --> F["Managed compute<br>A100 80GB"]:::azure
    F --> G["Score the live endpoint<br>log-probabilities or text"]:::score
    G --> H["Delete deployment"]:::azure
    classDef data fill:#e8f1fd,stroke:#257de0,color:#0b1020
    classDef train fill:#fff1e8,stroke:#f47230,color:#0b1020
    classDef azure fill:#0078d4,stroke:#004e8c,color:#ffffff
    classDef score fill:#e9f8ef,stroke:#2ea043,color:#0b1020
```

<p align="center"><em>Every model follows the same path: train off Azure, merge and check the weights, then serve on Foundry only long enough to score it.</em></p>

## Contents

- [Architecture](#architecture)
- [Decision model](#decision-model)
- [Document forgery detection](#document-forgery-detection)
- [FinQA](#finqa)
- [Training Qwen3.5 on a Mac](#training-qwen35-on-a-mac)
- [Layout](#layout)
- [Running it](#running-it)
- [Development](#development)
- [Citation](#citation)
- [Licence](#licence)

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

## Document forgery detection

Trained and tested on [DocTwin](https://github.com/UCSB-AI/DocTwin), where every forged page has its genuine twin. Each page is cut into overlapping 768 px tiles at full resolution, the model answers yes or no for each tile, and the page score is the highest P(yes). Training used 55,041 tiles from 1,826 DocTwin-Train pages, with LoRA on the language model and the vision encoder, on one RunPod A100. Every training forgery came from one editing model (flux2-klein); qwen-image-edit is held out. The checkpoint was chosen on validation pages only, and the test set was scored once.

| Model | Macro AUC | Worst cell | F1 / F2 / F3 qwen-image-edit (unseen) |
| --- | --- | --- | --- |
| Qwen3.5-0.8B base | 0.511 | 0.483 | |
| **Qwen3.5-0.8B tuned** | **0.966** | **0.946** | 0.978 / 0.946 / 0.978 |

5,985 DocTwin-Bench test pages (DocILE pages excluded, as they are not redistributed). The base row asks DocTwin's whole-page question rather than using tiles, so it shows what the untrained model does, not the same method without training. The tuned model ranks well but its probabilities are less well calibrated (ECE 0.076), and it does not locate the edit. See [`results/forgery_tiles_qwen3.5-0.8b_test_results.txt`](results/forgery_tiles_qwen3.5-0.8b_test_results.txt) and, for the base row, [`results/forgery_base_qwen3.5-0.8b_test_results.txt`](results/forgery_base_qwen3.5-0.8b_test_results.txt). The adapter is published at [bha6kar/Qwen3.5-0.8B-doc-forgery-detect](https://huggingface.co/bha6kar/Qwen3.5-0.8B-doc-forgery-detect), and the training scripts are in [`scripts/forgery/`](scripts/forgery/).

### Deployed on Microsoft Foundry

The tuned model was merged, registered on Microsoft Foundry with bring-your-own-weights and deployed on managed compute (one A100 80GB). The 1,627 test pages from the CORD and WildReceipt sources (12,869 tiles, every generator and edit setting) were sent through the live endpoint as images, reading P(yes) from the returned log-probabilities. It scored an **AUC of 0.968**, against 0.968 for the local vLLM run on the same pages; the median page score differed from the local one by less than 0.0001 (largest gap 0.031), and every page got the same yes or no call at 0.5. Median latency was 0.38 s per tile. The deployment and model version were deleted afterwards. See [`results/foundry_results_forgery_qwen.txt`](results/foundry_results_forgery_qwen.txt).

## FinQA

Scored on the first 100 dev questions and the first 300 test questions, thinking off, up to 400 new tokens, a 1% relative tolerance, with MLX on Apple Silicon. The first bar was the base Qwen3.5-4B; the second, after moving to the smaller model, was the base Qwen3.5-0.8B.

| Model | Dev /100 | Test /300 | Total /400 |
| --- | --- | --- | --- |
| **Qwen3.5-4B base** | 72 | 217 | **289** |
| 4B, self-distilled (round 2) | 72 | 209 | 281 |
| 4B, self-distilled (round 1) | 69 | 208 | 277 |
| 4B, distilled from `gpt-6-luna` answers | 64 | 190 | 254 |
| Phi-4-mini-instruct base | 57 | 178 | 235 |
| **0.8B, GRPO** | 66 | 174 | **240** |
| **0.8B, single-turn ATOD from Qwen3.5-9B, same budget as GRPO** | 68 | 176 | **244** |
| 0.8B, single-turn ATOD from Qwen3.5-9B, 200 steps on 800 questions | 65 | 172 | 237 |
| Qwen3.5-0.8B base | 58 | 145 | 203 |
| 0.8B, distilled from `gpt-6-luna` answers | 15 | 60 | 75 |
| 4B, first supervised fine-tune | 37 | | |
| 0.8B, single-turn ATOD from the 4B base, on the Mac | 11 | | |

Nothing beat the 4B base. On the 0.8B, reinforcement learning on a rented A100 did. **GRPO took Qwen3.5-0.8B from 203 to 240**, getting 59 questions newly right and 22 newly wrong against the base (two-sided sign test p < 0.0001). **ATOD with Qwen3.5-9B as the teacher, on the same 1,200 questions and 300 steps, reached 244** (66 gained, 25 lost, p < 0.0001). Against each other the two are statistically tied: 30 questions only ATOD gets right and 26 only GRPO gets right (p = 0.69). On FinQA, where the correctness reward is unambiguous, the teacher gives at most a small gain and costs a 9B model in memory for every step. An earlier ATOD run with two thirds of the budget scored 237. The adapters are published at [bha6kar/Qwen3.5-0.8B-finqa-grpo](https://huggingface.co/bha6kar/Qwen3.5-0.8B-finqa-grpo) and [bha6kar/Qwen3.5-0.8B-finqa-atod](https://huggingface.co/bha6kar/Qwen3.5-0.8B-finqa-atod); scores are in [`results/finqa_grpo_qwen3.5-0.8b_results.txt`](results/finqa_grpo_qwen3.5-0.8b_results.txt), [`results/finqa_atod_same_budget_qwen3.5-0.8b_results.txt`](results/finqa_atod_same_budget_qwen3.5-0.8b_results.txt) and [`results/finqa_atod_qwen3.5-0.8b_results.txt`](results/finqa_atod_qwen3.5-0.8b_results.txt).

What the runs taught:

- **Check that a merge changed the weights.** `PeftModel.merge_and_unload` silently merged nothing for Qwen3.5: TRL trains on the multimodal class, whose layer names differ from the text-only class `AutoModelForCausalLM` loads. The first scores of both GPU runs were therefore the base model, and identical to each other. `finslm` now merges directly and fails on any unmatched module.

- **Teacher distillation copies style, not skill.** The teacher's visible answers were short (median about 150 characters against about 630 for the student), so the students learnt to drop their working and lost accuracy.
- **Self-distillation holds level but does not climb.** Training on the base model's own correct answers stays within a few points of base.
- **On-policy distillation needs a small learning rate.** The ATOD run ([arXiv 2606.27814](https://arxiv.org/abs/2606.27814)), with the 0.8B sampling and the 4B scoring every token plus a correctness reward, collapsed within seven steps at a learning rate of 2e-5, twenty times the paper's.

**The same-budget 0.8B ATOD model was deployed on Microsoft Foundry** with bring-your-own-weights on managed compute (A100 80GB) and scored **247/400 from the live endpoint** (dev 66/100, test 181/300, median latency 1.2 s), against 244 locally; the endpoint and the Mac give the same text on 198 of the 400 questions, and the rest differ by vLLM against MLX numerics (8 questions right only on Foundry, 5 only locally). Qwen3.5-0.8B's chat template leaves thinking off by default, so the endpoint ran without thinking like the local evaluation. The deployment existed for about 30 minutes and was deleted with its model version afterwards, see [`results/foundry_results_finqa_atod08.txt`](results/foundry_results_finqa_atod08.txt).

Two 4B fine-tunes were deployed on Microsoft Foundry managed compute (A100 80GB), answered the dev questions from the live endpoint and were deleted afterwards: the first supervised fine-tune scored 30/100 (37 locally) and the first self-distilled model 49/100 (69 locally), see [`results/foundry_results.txt`](results/foundry_results.txt) and [`results/foundry_results_distill.txt`](results/foundry_results_distill.txt). The endpoint served with thinking on, and 24 of the self-distilled model's endpoint answers had no parsable number.

## Training Qwen3.5 on a Mac

Qwen3.5 mixes full attention with gated delta (linear attention) layers. The fused Metal kernel for those layers has no backward pass, so training must call `model.train()`, which switches them to a per-token loop. That loop stores every per-token state, so memory and time grow sharply with batch size: one 0.8B step on about 300 tokens took 1.6 s at batch 1 and 112 s at batch 8. Train at batch 1 with gradient accumulation, and evaluate the accumulated gradients after every example so the lazy graphs do not pile up. Keep the learning rate at or below 2e-5 for supervised training at that batch size: 1e-4 made the decision model worse than base.

## Layout

| Path | What it holds |
| --- | --- |
| `src/finslm/cli.py` | The `finslm` command line |
| `src/finslm/config.py` | YAML config loading with `extends:` inheritance |
| `src/finslm/finqa/` | FinQA prompts, answer parsing and tolerance scoring, worked-step data, distillation, MLX and vLLM evaluation |
| `src/finslm/decision/` | Decision prompts, soft labels, metrics (accuracy, record accuracy, ECE, soft loss), data generation, training and evaluation |
| `src/finslm/train/` | `mlx_lm.lora` wrapper, GRPO and ATOD in MLX, GRPO and ATOD with TRL and vLLM |
| `src/finslm/backends/` | MLX and vLLM helpers |
| `src/finslm/merge.py` | Folds an MLX LoRA adapter into Hugging Face weights |
| `src/finslm/forgery/` | Tiling, prompt and P(yes) for the forgery detector |
| `src/finslm/foundry.py` | Merge, register, deploy on Foundry, score the live endpoint (FinQA, decision or forgery), delete |
| `scripts/forgery/` | The GPU scripts that trained and tested the forgery detector |
| `configs/` | One YAML file per experiment; shared settings sit in each folder's `base.yaml` |
| `tests/` | Unit tests for the pure logic |
| `results/` | The scores quoted in this README |
| `data/decision/` | The synthetic decision dataset |

The model is a setting: to run an experiment on another model, copy a config, change `model` and keep `extends:` pointing at the shared base. Paths inside configs are relative to the repository root, and `extends:` is relative to the config file.

## Running it

Install [uv](https://docs.astral.sh/uv/), then pick the extras for your machine: `mlx` for Apple Silicon, `gpu` for an NVIDIA GPU (TRL, vLLM, PEFT), `azure` for Foundry.

```bash
uv sync --extra mlx
uv run finslm train decision configs/decision/qwen3.5-0.8b.yaml
uv run finslm eval decision configs/decision/qwen3.5-0.8b.yaml --adapter outputs/decision_adapter --label tuned
```

Every command takes a config path; `uv run finslm --help` and `uv run finslm <command> --help` list the options.

| Command | What it does |
| --- | --- |
| `finslm prepare finqa <config>` | FinQA programs as worked-step training data |
| `finslm prepare decision <config> [--pilot]` | Synthetic decision records and soft labels from an OpenAI teacher, with every call cached |
| `finslm train sft <config> [--dry-run]` | Supervised LoRA with `mlx_lm.lora` |
| `finslm train decision <config>` | Soft-label LoRA on the option letters |
| `finslm train grpo-mlx <config>`, `finslm train atod-mlx <config>` | GRPO and single-turn ATOD in MLX |
| `finslm train grpo <config>`, `finslm train atod <config>` | GRPO and single-turn ATOD with TRL and vLLM on one GPU, then merge and score |
| `finslm distill self <config>`, `finslm distill teacher <config> [--pilot]` | Self-distillation and teacher distillation data |
| `finslm eval finqa <config> [--adapter DIR] [--split dev\|test] [--backend mlx\|vllm]` | FinQA accuracy |
| `finslm eval decision <config> [--adapter DIR] [--limit N]` | Decision accuracy, record accuracy, ECE and soft loss |
| `finslm merge <config>` | Merge an adapter into Hugging Face weights |
| `finslm deploy foundry <config>` | Deploy on Foundry, score the live endpoint and delete |

FinQA data goes in `data/finqa/` (`train.json`, `dev.json` and `test.json` from the FinQA repository). `prepare decision` and `distill teacher` need `OPENAI_API_KEY`. `deploy foundry` needs `uv sync --extra mlx --extra azure`, an Azure CLI login, the `azd` CLI, `AZURE_SUBSCRIPTION_ID` and optionally `AZURE_RESOURCE_GROUP`; it creates billable resources and deletes them at the end.

### Reproducing the results

Every evaluation writes `outputs/<prefix>_<label>.jsonl`; dev scores print as `FinQA dev <label>: ...` and test scores (`--split test`) as `FinQA test <label>: ...`.

| Result | Commands |
| --- | --- |
| Decision, Qwen3.5-0.8B base and tuned | `finslm eval decision configs/decision/qwen3.5-0.8b.yaml`; `finslm train decision configs/decision/qwen3.5-0.8b.yaml`; `finslm eval decision configs/decision/qwen3.5-0.8b.yaml --adapter outputs/decision_adapter` |
| Decision, Phi-4-mini base and tuned | The same three commands with `configs/decision/phi-4-mini.yaml`, labels `phi_base` and `phi_tuned`, adapter `outputs/decision_phi_adapter` |
| Decision, learning rate 1e-4 | `configs/decision/qwen3.5-0.8b-lr1e-4.yaml`, adapter `outputs/decision_adapter_lr1e-4`, label `tuned_lr1e-4` |
| Decision on Foundry | `finslm deploy foundry configs/foundry/decision-qwen3.5-0.8b.yaml` |
| FinQA, Qwen3.5-4B base | `finslm eval finqa configs/finqa/qwen3.5-4b.yaml` (add `--split test` for the 300 test questions) |
| FinQA, Phi-4-mini and Qwen3.5-0.8B base | `finslm eval finqa configs/finqa/phi-4-mini.yaml --label phi_base`, `finslm eval finqa configs/finqa/qwen3.5-0.8b.yaml --label small_base` |
| 4B, first supervised fine-tune | `finslm prepare finqa configs/finqa/qwen3.5-4b.yaml`; `finslm train sft configs/finqa/sft/qwen3.5-4b-programs.yaml`; `finslm eval finqa configs/finqa/qwen3.5-4b.yaml --adapter outputs/finqa_adapter` |
| 4B, self-distilled (round 1) | `finslm distill self configs/finqa/distill-self-round1-qwen3.5-4b.yaml`; `finslm train sft configs/finqa/sft/qwen3.5-4b-self-round1.yaml`; evaluate with `--adapter outputs/finqa_distill_adapter --label distill` |
| 4B, self-distilled (round 2) | `finslm distill self configs/finqa/distill-self-qwen3.5-4b.yaml`; `finslm train sft configs/finqa/sft/qwen3.5-4b-self-round2.yaml`; evaluate with `--adapter outputs/finqa_distill_v2_adapter --label distill_v2` |
| 4B and 0.8B distilled from `gpt-6-luna` | `finslm distill teacher configs/finqa/distill-teacher-gpt-6-luna.yaml`; `finslm train sft configs/finqa/sft/qwen3.5-4b-teacher-gpt-6-luna.yaml` (or `qwen3.5-0.8b-teacher-gpt-6-luna.yaml`); evaluate with `--label teacher_luna` (or the 0.8B config and `--label small_luna`) |
| 0.8B, GRPO (A100) | `finslm train grpo configs/finqa/grpo-qwen3.5-0.8b.yaml`; `finslm merge` the adapter; `finslm eval finqa configs/finqa/qwen3.5-0.8b.yaml --model <merged> --label grpo08` (and `--split test`) |
| 0.8B, ATOD from Qwen3.5-9B, same budget (A100) | `finslm train atod configs/finqa/atod-qwen3.5-0.8b-same-budget.yaml`; then merge and evaluate as above with `--label atodfair08` |
| 0.8B, ATOD from Qwen3.5-9B, 200 steps (A100) | `finslm train atod configs/finqa/atod-qwen3.5-0.8b.yaml`; then merge and evaluate as above with `--label atod08` |
| 0.8B, single-turn ATOD on the Mac | `finslm train atod-mlx configs/finqa/atod-mlx-qwen3.5-0.8b.yaml`; `finslm eval finqa configs/finqa/qwen3.5-0.8b.yaml --adapter outputs/finqa_atod_adapter --label atod` |
| 0.8B ATOD on Foundry | `finslm deploy foundry configs/foundry/finqa-atod-qwen3.5-0.8b.yaml` |
| 4B fine-tunes on Foundry | `finslm deploy foundry configs/foundry/finqa-sft-qwen3.5-4b.yaml` and `configs/foundry/finqa-self-round1-qwen3.5-4b.yaml` |

The 4B GPU runs (`configs/finqa/grpo-qwen3.5-4b.yaml`, `atod-qwen3.5-4b.yaml`) were stopped early in favour of the 0.8B, and the MLX GRPO run (`configs/finqa/grpo-mlx-qwen3.5-4b.yaml`) was too slow on the Mac, so they have no results.

## Development

```bash
uv sync --extra dev
uv run ruff check
uv run ruff format --check
uv run pytest
```

The tests cover the pure logic (prompts, answer parsing and tolerance scoring, decision metrics, config inheritance, the ATOD schedule) and import no MLX, torch, vLLM or Azure modules, so they run anywhere. CI runs the same four commands on Ubuntu with Python 3.12.

## Citation

If this work is useful to you, please cite the repository:

```bibtex
@misc{saikia2026_finance_slm_foundry,
  author       = {Bhaskar Saikia},
  title        = {Small finance language models on Microsoft Foundry},
  year         = {2026},
  howpublished = {\url{https://github.com/th3jarvis/finance-slm-foundry}}
}
```

## Licence

MIT. Base models keep their own licences: Qwen3.5 under Apache 2.0, Phi-4-mini under MIT.
