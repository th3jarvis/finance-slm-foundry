"""finslm distill teacher: a stronger OpenAI model answers the self-distillation questions; where it misses, it is shown
the reference answer and asked for a worked solution. Its answer is kept if short enough, else the base model's own
correct answer from the self-distillation run. Answers are cached, so a rerun only asks for what is missing."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import BadRequestError, OpenAI
from transformers import AutoTokenizer

from finslm.finqa.data import distill_candidates, write_shuffled
from finslm.finqa.prompts import prompt_text
from finslm.finqa.scoring import correct, has_answer_line, parse
from finslm.jsonl import load_keyed


def run(cfg: dict, pilot: bool = False) -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    def ask(job, hint=False):
        split, row = job
        user = prompt_text(row, cfg["instruction"])
        if hint:
            user += "\n\n" + cfg["teacher_hint"].format(gold=row["qa"]["exe_ans"], program=row["qa"]["program"])
        try:
            extra = {} if cfg["teacher_temperature"] is None else {"temperature": cfg["teacher_temperature"]}
            resp = client.chat.completions.create(
                model=cfg["teacher_model"],
                **extra,
                messages=[{"role": "system", "content": cfg["teacher_system"]}, {"role": "user", "content": user}],
            )
        except BadRequestError as e:
            # The safety filter occasionally flags an ordinary report extract; those questions are skipped.
            return {
                "key": [split, row["id"]],
                "ok": False,
                "gold": row["qa"]["exe_ans"],
                "output": "",
                "tokens_in": 0,
                "tokens_out": 0,
                "error": str(e)[:200],
            }
        text = resp.choices[0].message.content or ""
        gold = row["qa"]["exe_ans"]
        ok = has_answer_line(text) and correct(parse(text), gold, cfg["rel_tolerance"])
        return {
            "key": [split, row["id"]],
            "ok": ok,
            "gold": gold,
            "output": text,
            "tokens_in": resp.usage.prompt_tokens,
            "tokens_out": resp.usage.completion_tokens,
        }

    def short(text):
        return len(tok.encode(text)) <= cfg["teacher_max_answer_tokens"]

    def ask_all(path, jobs, hint=False):
        path = Path(path)
        done = load_keyed(path)
        pending = [(s, r) for s, r in jobs if (s, r["id"]) not in done]
        print(f"{path.name}: {len(done)} cached, {len(pending)} to ask", flush=True)
        with path.open("a") as f, ThreadPoolExecutor(cfg["teacher_concurrency"]) as pool:
            for i, rec in enumerate(pool.map(lambda j: ask(j, hint), pending), 1):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[tuple(rec["key"])] = rec
                if i % 100 == 0:
                    print(f"{i}/{len(pending)}", flush=True)
        recs = [done[(s, r["id"])] for s, r in jobs]
        print(
            f"{path.name}: correct {sum(r['ok'] for r in recs)}/{len(recs)}; "
            f"tokens in {sum(r['tokens_in'] for r in recs)}, out {sum(r['tokens_out'] for r in recs)}",
            flush=True,
        )
        return done

    # Same questions, in the same order, as the self-distillation rounds.
    todo = distill_candidates(cfg)
    if pilot:
        todo = todo[: cfg["teacher_pilot"]]
    done = ask_all(cfg["teacher_raw"], todo)
    missed = [(s, r) for s, r in todo if not done[(s, r["id"])]["ok"]]
    hinted = ask_all(cfg["teacher_hint_raw"], missed, hint=True)
    if pilot:
        return

    # Teacher answers first, then the teacher's answer with the reference shown, then the base model's own answer.
    greedy = load_keyed(cfg["distill_raw"])
    out = Path(cfg["teacher_dir"])
    out.mkdir(parents=True, exist_ok=True)
    limits = {"train": cfg["distill_train_examples"], "valid": cfg["valid_examples"]}
    for split in ("train", "valid"):
        kept, source = [], {"teacher": 0, "hinted": 0, "base": 0}
        for s, row in todo:
            if s != split:
                continue
            key = (s, row["id"])
            t, h, b = done[key], hinted.get(key), greedy.get(key)
            if t["ok"] and short(t["output"]):
                text, src = t["output"], "teacher"
            elif h and h["ok"] and short(h["output"]):
                text, src = h["output"], "hinted"
            elif b and b["ok"]:
                text, src = b["output"], "base"
            else:
                continue
            msgs = [
                {"role": "user", "content": prompt_text(row, cfg["instruction"])},
                {"role": "assistant", "content": text.strip()},
            ]
            # Render to text first: with tokenize=True this tokenizer returns a dict, not a list of token ids.
            if len(tok.encode(tok.apply_chat_template(msgs, tokenize=False))) <= cfg["max_seq_length"]:
                kept.append({"messages": msgs})
                source[src] += 1
        write_shuffled(out, split, kept, limits[split], cfg["seed"])
        print(f"{split}: {len(kept)} kept ({source}), written {min(len(kept), limits[split])}")
