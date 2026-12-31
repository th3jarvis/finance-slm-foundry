# Forgery detector: GPU scripts as run

These are the scripts that trained and scored the document forgery detector on a rented RunPod A100, kept as they ran (paths assume `/root/work` on the pod). The tiling and prompt are also in `src/finslm/forgery/tiles.py`, which the Foundry scorer uses.

| Script | What it does |
| --- | --- |
| `fsetup.sh` | Clones DocTwin and installs the pinned vLLM, TRL, transformers and PEFT versions |
| `pipeline.sh` | Full run: setup, DocTwin data, tiles, training |
| `build_tiles.sh`, `build_tiles.py` | Cuts DocTwin-Train pages into 768 px tiles (stride 512) and labels a tile positive only when it holds a whole edit box |
| `train08.sh`, `train_tiles.py` | LoRA r32 / alpha 64 on every linear layer, language model and vision encoder, 2 epochs, loss on the answer tokens only |
| `val_ckpt.sh`, `finslm_merge.py`, `score_tiles.py val` | Merges a checkpoint and scores the validation pages (paired AUC), used to pick checkpoint 3200 |
| `score_tiles.py bench` | Scores DocTwin-Bench through DocTwin's runner, then `eval/metrics.py` reports the test table (run once, on checkpoint 3200) |
| `base_eval.sh`, `run_logprob.py` | The untrained base model with DocTwin's whole-page question, for the base row |

Set `VLLM_USE_FLASHINFER_SAMPLER=0` when scoring, or the flashinfer sampler build fails on this vLLM version.
