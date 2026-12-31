"""Page-level forgery scores from tiles: every page is cut into overlapping full-resolution tiles, the model gives
P(yes) for each, and the page score is the highest. Two modes:

    python score_tiles.py val <model> <manifest.json> <corpus root> <out.json>
        DocTwin-Train validation pages: writes per-page scores and prints the paired AUC (each forgery against its own
        genuine twin) and the AUC over all pages, for choosing settings without touching the test set.
    python score_tiles.py bench <model> <tag> <ids file> <outputs dir>
        DocTwin-Bench through DocTwin's runner contract, so eval/metrics.py scores the results."""

import json
import math
import sys
from pathlib import Path

from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from tiles import PROMPT, tile_boxes

Image.MAX_IMAGE_PIXELS = None
DOCTWIN = Path("/root/work/doctwin")


class Scorer:
    def __init__(self, model: str):
        processor = AutoProcessor.from_pretrained(model)
        self.prefix = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.llm = LLM(model, max_model_len=4096, gpu_memory_utilization=float(__import__("os").environ.get("GPU_FRAC", "0.85")), limit_mm_per_prompt={"image": 1})
        self.params = SamplingParams(temperature=0, max_tokens=1, logprobs=20)

    def pages(self, paths: list[Path]) -> list[dict]:
        reqs, owner = [], []
        for i, p in enumerate(paths):
            img = Image.open(p).convert("RGB")
            for t in tile_boxes(*img.size):
                reqs.append({"prompt": self.prefix, "multi_modal_data": {"image": img.crop(t)}})
                owner.append(i)
        tiles = [[] for _ in paths]
        for i, out in zip(owner, self.llm.generate(reqs, self.params, use_tqdm=False)):
            probs = {}
            for lp in out.outputs[0].logprobs[0].values():
                w = (lp.decoded_token or "").strip().lower()
                probs[w] = probs.get(w, 0.0) + math.exp(lp.logprob)
            yes, no = probs.get("yes", 0.0), probs.get("no", 0.0)
            tiles[i].append(yes / (yes + no) if yes + no else 0.5)
        return [{"score": max(t), "tiles": len(t)} for t in tiles]


def val(model, manifest, root, out):
    entries = json.load(open(manifest))
    items = {}
    for e in entries:
        items.setdefault(e["real"], {"label": 0, "pair": None})
        for f in (e.get("fake_single"), e.get("fake_multi")):
            if f:
                items[f["path"]] = {"label": 1, "pair": e["real"], "setting": f["setting"], "status": f["status"]}
    paths = list(items)
    scorer = Scorer(model)
    scores = {}
    for s in range(0, len(paths), 64):
        chunk = paths[s : s + 64]
        for p, r in zip(chunk, scorer.pages([Path(root) / p for p in chunk])):
            scores[p] = r["score"]
    labels = [items[p]["label"] for p in paths]
    allauc = roc_auc_score(labels, [scores[p] for p in paths])
    pairs = [(scores[p], scores[it["pair"]]) for p, it in items.items() if it["label"]]
    paired = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)
    by = {}
    for p, it in items.items():
        if it["label"]:
            a, b = scores[p], scores[it["pair"]]
            by.setdefault(it["setting"], []).append(1.0 if a > b else 0.5 if a == b else 0.0)
    line = f"val {model}: paired AUC {paired:.4f}, all-pages AUC {allauc:.4f}, " + ", ".join(
        f"{k} {sum(v) / len(v):.3f}" for k, v in sorted(by.items())
    )
    print(line, flush=True)
    Path(out).write_text(json.dumps({"summary": line, "scores": scores}, indent=1))


def bench(model, tag, ids, outputs):
    sys.path[:0] = [str(DOCTWIN / "eval" / "baselines"), str(DOCTWIN / "eval")]
    import argparse

    import runner_lib as R

    a = argparse.Namespace(eval_dir=str(DOCTWIN / "eval"), outputs=outputs, tag=tag, data_root=str(DOCTWIN / "doctwin_data"),
                           ids=ids, settings="", generators="", roles="", per_class=0, limit=0, seed=0,
                           num_shards=1, shard=0, thr=0.5, image_score="max", no_cudnn=False, gpu="0",
                           no_localization=True, load_only=False, merge=False)
    rows, root, _ = R.setup(a, localizes=False)
    res = R.Results(tag, rows, a, root=root, outputs=outputs, localizes=False, primary_thr=0.5, image_score="max",
                    weights=[], upstream=None,
                    extra_meta={"family": "mllm", "task": "detect", "provider": "vllm-tiles", "model_id": model,
                                "score_from": "max over tiles of P(yes)", "sweeps": False, "emits_mask": False})
    todo = [r for r in res.todo() if res.path(r).is_file()]
    print(f"[{tag}] {len(todo)} pages", flush=True)
    scorer = Scorer(model)
    for s in range(0, len(todo), 64):
        chunk = todo[s : s + 64]
        for row, r in zip(chunk, scorer.pages([res.path(x) for x in chunk])):
            res.add(row, score=round(r["score"], 6), extra={"tiles": r["tiles"]})
        print(f"[{tag}] {min(s + 64, len(todo))}/{len(todo)}", flush=True)
    return res.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "val":
        val(*sys.argv[2:6])
    else:
        raise SystemExit(bench(*sys.argv[2:6]))
