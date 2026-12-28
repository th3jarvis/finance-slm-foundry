import json
import random
from pathlib import Path

import yaml
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from finqa_scoring import correct, parse, prompt_text

cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
data = Path(cfg["data_dir"])


def has_answer_line(text):
    # Answers cut off by max_tokens fall back to the last line in parse(), so require an explicit answer.
    return any(line.lower().startswith("answer:") for line in text.strip().splitlines())


def candidates():
    train_rows = json.loads((data / "train.json").read_text())
    random.Random(cfg["seed"]).shuffle(train_rows)
    dev_rows = json.loads((data / "dev.json").read_text())
    # The first eval_examples dev rows are the accuracy test, so validation comes from the rows after them.
    return [("train", r) for r in train_rows[: cfg["distill_candidates"]]] + [
        ("valid", r) for r in dev_rows[cfg["eval_examples"] :][: cfg["distill_valid_candidates"]]
    ]


def generate_into(path, jobs, sampler=None):
    """jobs are (key, split, row); results are appended to path so an interrupted run resumes where it stopped."""
    path = Path(path)
    done = {}
    if path.exists():
        done = {tuple(r["key"]): r for r in map(json.loads, path.read_text().splitlines())}
    pending = [j for j in jobs if tuple(j[0]) not in done]
    print(f"{path.name}: {len(done)} already generated, {len(pending)} to go", flush=True)
    with path.open("a") as f:
        for start in range(0, len(pending), cfg["distill_batch"]):
            chunk = pending[start : start + cfg["distill_batch"]]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": prompt_text(r, cfg["instruction"])}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for _, _, r in chunk
            ]
            texts = batch_generate(model, tok, prompts, max_tokens=cfg["max_tokens"], sampler=sampler).texts
            for (key, split, row), text in zip(chunk, texts):
                gold = row["qa"]["exe_ans"]
                ok = has_answer_line(text) and correct(parse(text), gold, cfg["rel_tolerance"])
                rec = {"key": list(key), "split": split, "id": row["id"], "gold": gold, "ok": ok, "output": text}
                f.write(json.dumps(rec) + "\n")
                done[tuple(key)] = rec
            f.flush()
            print(f"{start + len(chunk)}/{len(pending)}", flush=True)
    return done


def fits(msgs):
    # Truncation would cut off the answer at the end, so long examples are dropped instead.
    return len(tok.apply_chat_template(msgs)) <= cfg["max_seq_length"]


model, tok = load(cfg["mlx_model"])
todo = candidates()
greedy = generate_into(cfg["distill_raw"], [((s, r["id"]), s, r) for s, r in todo])
hard = [r for s, r in todo if s == "train" and not greedy[(s, r["id"])]["ok"]]
sampler = make_sampler(temp=cfg["distill_temperature"], top_p=cfg["distill_top_p"])
jobs = [((r["id"], k), "train", r) for r in hard for k in range(cfg["distill_samples"])]
samples = generate_into(cfg["distill_samples_raw"], jobs, sampler)

out = Path(cfg["distill_dir"])
out.mkdir(parents=True, exist_ok=True)
limits = {"train": cfg["distill_train_examples"], "valid": cfg["valid_examples"]}
for split in ("train", "valid"):
    kept, recovered = [], 0
    for s, row in todo:
        if s != split:
            continue
        rec = greedy[(split, row["id"])]
        if not rec["ok"] and split == "train":
            rec = next((samples[(row["id"], k)] for k in range(cfg["distill_samples"]) if samples[(row["id"], k)]["ok"]), None)
            recovered += rec is not None
        if not rec or not rec["ok"]:
            continue
        msgs = [
            {"role": "user", "content": prompt_text(row, cfg["instruction"])},
            {"role": "assistant", "content": rec["output"].strip()},
        ]
        if fits(msgs):
            kept.append({"messages": msgs})
    random.Random(cfg["seed"]).shuffle(kept)
    (out / f"{split}.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept[: limits[split]]))
    print(f"{split}: {len(kept)} fit, written {min(len(kept), limits[split])}, recovered by sampling {recovered}")
