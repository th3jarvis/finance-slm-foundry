"""finslm distill self: the base model answers the distillation questions greedily; questions it misses are retried with
sampling, and one correct answer per question is kept as chat-format training data for mlx_lm.lora. Raw answers are
appended to the configured files as they arrive, so an interrupted run resumes where it stopped."""

import json
from pathlib import Path

from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_sampler

from finslm.backends.mlx import chat_prompt, load
from finslm.finqa.data import distill_candidates, write_shuffled
from finslm.finqa.prompts import prompt_text
from finslm.finqa.scoring import correct, has_answer_line, parse
from finslm.jsonl import load_keyed


def run(cfg: dict) -> None:
    model, tok = load(cfg["model"])

    def generate_into(path, jobs, sampler=None):
        """jobs are (key, split, row)."""
        path = Path(path)
        done = load_keyed(path)
        pending = [j for j in jobs if tuple(j[0]) not in done]
        print(f"{path.name}: {len(done)} already generated, {len(pending)} to go", flush=True)
        with path.open("a") as f:
            for start in range(0, len(pending), cfg["distill_batch"]):
                chunk = pending[start : start + cfg["distill_batch"]]
                prompts = [chat_prompt(tok, prompt_text(r, cfg["instruction"])) for _, _, r in chunk]
                texts = batch_generate(model, tok, prompts, max_tokens=cfg["max_tokens"], sampler=sampler).texts
                for (key, split, row), text in zip(chunk, texts, strict=True):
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

    todo = distill_candidates(cfg)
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
                retries = (samples[(row["id"], k)] for k in range(cfg["distill_samples"]))
                rec = next((r for r in retries if r["ok"]), None)
                recovered += rec is not None
            if not rec or not rec["ok"]:
                continue
            msgs = [
                {"role": "user", "content": prompt_text(row, cfg["instruction"])},
                {"role": "assistant", "content": rec["output"].strip()},
            ]
            if fits(msgs):
                kept.append({"messages": msgs})
        write_shuffled(out, split, kept, limits[split], cfg["seed"])
        print(f"{split}: {len(kept)} fit, written {min(len(kept), limits[split])}, recovered by sampling {recovered}")
