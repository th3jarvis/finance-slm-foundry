"""Scores a local vision-language model on DocTwin-Bench with the DocTwin questions and prompts, reading the answer
from token probabilities instead of a stated confidence. The assistant turn is opened with the start of the JSON reply
the prompt asks for ('{"altered": "' or '{"region": "'), and the next token's probabilities give P(yes) for detect
and the chosen letter for locate. Results go through DocTwin's runner contract, so eval/metrics.py scores them.

    python run_logprob.py --model <hf id or merged dir> --task detect|locate --tag <tag> --ids <ids file>"""

import math
import sys
from pathlib import Path

DOCTWIN = Path("/root/work/doctwin")
sys.path[:0] = [str(DOCTWIN / "eval" / "baselines"), str(DOCTWIN / "eval")]

import runner_lib as R  # noqa: E402
from PIL import Image  # noqa: E402
from run_mllm import build_prompt, item_for, load_gt, report_locate, save_block  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

PREFILL = {"detect": '{"altered": "', "locate": '{"region": "'}


def load_image(path: Path, max_side: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
    return img


def first_token_probs(output, processor) -> dict[str, float]:
    probs: dict[str, float] = {}
    for lp in output.outputs[0].logprobs[0].values():
        word = (lp.decoded_token or "").strip().lower()
        if word:
            probs[word] = probs.get(word, 0.0) + math.exp(lp.logprob)
    return probs


def main() -> int:
    ap = R.base_parser("finslm", __doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=("detect", "locate"), required=True)
    ap.add_argument("--gt-dir", type=Path, default=Path("eval/gt"))
    ap.add_argument("--max-side", type=int, default=1568)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    rows, root, _ = R.setup(a, localizes=False)
    by_ep, by_page = load_gt(a.gt_dir, a.task)
    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, localizes=False, primary_thr=a.thr,
                    image_score=a.image_score, weights=[], upstream=None,
                    extra_meta={"family": "mllm", "task": a.task, "provider": "vllm-logprob", "model_id": a.model,
                                "max_side": a.max_side, "score_from": "next-token probability after " + PREFILL[a.task],
                                "sweeps": False, "emits_mask": False, "gt_dir": str(a.gt_dir),
                                **({"detection_native": False} if a.task == "locate" else {})})
    jobs = []
    for row in res.todo():
        item = item_for(row, by_ep, by_page)
        if item is None:
            continue
        if a.task == "locate" and (row["role"] == "negative" or row["setting"] not in item["settings"]):
            continue
        if not res.path(row).is_file():
            continue
        jobs.append((row, item))
    print(f"[{a.tag}] {len(jobs)} questions", flush=True)

    processor = AutoProcessor.from_pretrained(a.model)
    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 1})
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for start in range(0, len(jobs), a.batch):
        chunk = jobs[start : start + a.batch]
        reqs = []
        for row, item in chunk:
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": build_prompt(a.task, row, item)}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": text + PREFILL[a.task],
                         "multi_modal_data": {"image": load_image(res.path(row), a.max_side)}})
        for (row, item), out in zip(chunk, llm.generate(reqs, params, use_tqdm=False)):
            probs = first_token_probs(out, processor)
            if a.task == "detect":
                yes, no = probs.get("yes", 0.0), probs.get("no", 0.0)
                score = yes / (yes + no) if yes + no > 0 else 0.5
                res.add(row, score=round(score, 6), extra={"p_yes": yes, "p_no": no, "prompt_id": item["prompt_id"],
                                                           "max_side": a.max_side})
            else:
                ids = [o["id"] for o in item["options"]]
                pick = max(ids, key=lambda i: probs.get(i.lower(), 0.0))
                correct = pick == item["answer"]
                res.add(row, score=1.0 if correct else 0.0,
                        extra={"region_pick": pick, "region_gt": item["answer"], "region_correct": correct,
                               "region_k": item["k"], "region_confidence": round(100 * probs.get(pick.lower(), 0.0)),
                               "region_flags": item.get("flags") or [],
                               "region_value_type": (item.get("asked_about") or {}).get("value_type"),
                               "prompt_id": item["prompt_id"], "no_image": False, "max_side": a.max_side})
        print(f"[{a.tag}] {min(start + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    rc = res.close()
    if a.task == "locate":
        save_block(a, report_locate(list(res.scored.values()), a), key="locate")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
