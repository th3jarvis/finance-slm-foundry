"""Builds the synthetic finance decision dataset: the teacher writes varied records, then several independent
annotation passes per record are pooled into soft labels. Every call is cached, so a rerun only asks for what is missing."""
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from openai import BadRequestError, OpenAI

cfg = yaml.safe_load(Path("config/decision.yaml").read_text())
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
# "pilot" asks for one batch per workflow into a separate cache, to check quality and cost first.
PILOT = len(sys.argv) > 1 and sys.argv[1] == "pilot"
cache_dir = Path("outputs/decision_pilot" if PILOT else "outputs/decision")
cache_dir.mkdir(parents=True, exist_ok=True)
MIXES = [
    "mostly routine, everyday cases with one or two borderline ones",
    "a balanced mix of clearly fine, borderline and clearly problematic cases",
    "mostly borderline or ambiguous cases where reasonable analysts could disagree",
    "several clearly problematic cases mixed with routine ones",
]


def chat(prompt):
    resp = client.chat.completions.create(
        model=cfg["teacher_model"],
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content), resp.usage


def cached(path, jobs, fn):
    """jobs are (key, payload); results are appended as they arrive."""
    path = cache_dir / path
    done = {}
    if path.exists():
        done = {tuple(r["key"]): r for r in map(json.loads, path.read_text().splitlines())}
    pending = [j for j in jobs if tuple(j[0]) not in done]
    print(f"{path.name}: {len(done)} cached, {len(pending)} to ask", flush=True)

    def run(job):
        key, payload = job
        try:
            result, usage = fn(payload)
            return {"key": list(key), "result": result, "tokens_in": usage.prompt_tokens, "tokens_out": usage.completion_tokens}
        except (BadRequestError, json.JSONDecodeError) as e:
            return {"key": list(key), "result": None, "error": str(e)[:200], "tokens_in": 0, "tokens_out": 0}

    with path.open("a") as f, ThreadPoolExecutor(cfg["concurrency"]) as pool:
        for i, rec in enumerate(pool.map(run, pending), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[tuple(rec["key"])] = rec
            if i % 200 == 0:
                print(f"{i}/{len(pending)}", flush=True)
    print(f"{path.name}: tokens in {sum(r['tokens_in'] for r in done.values())}, out {sum(r['tokens_out'] for r in done.values())}", flush=True)
    return done


def record_prompt(payload):
    name, batch = payload
    wf = cfg["workflows"][name]
    mix = MIXES[batch % len(MIXES)]
    return chat(
        f"Write {cfg['records_per_call']} realistic, varied, fictional records for this setting.\n\n"
        f"Setting: {wf['describe']}\n\nThis batch should contain {mix}. Use fictional company and person names, "
        "vary amounts, wording and formats, and keep each record between 40 and 150 words. Write each record as "
        "the analyst would see it (plain text or simple key: value lines). Do not include any judgement or answer.\n\n"
        f'Return JSON: {{"records": ["record 1 text", "record 2 text", ...]}} with exactly {cfg["records_per_call"]} records.'
    )


def annotate_prompt(payload):
    name, text = payload
    qs = cfg["workflows"][name]["questions"]
    listing = "\n".join(f"- {q}: one of {spec['options']}" for q, spec in qs.items())
    return chat(
        "You are an experienced finance operations analyst. Read the record and answer each question with exactly one "
        f"of the allowed options, using your own judgement.\n\nRecord:\n{text}\n\nQuestions:\n{listing}\n\n"
        "Return JSON with one key per question and the chosen option as the value."
    )


rng = random.Random(cfg["seed"])
per_wf = cfg["train_per_workflow"] + cfg["test_per_workflow"]
calls = 1 if PILOT else -(-per_wf // cfg["records_per_call"])
rec_jobs = [((name, b), (name, b)) for name in cfg["workflows"] for b in range(calls)]
batches = cached("records.jsonl", rec_jobs, record_prompt)

records = []
for name in cfg["workflows"]:
    texts = []
    for b in range(calls):
        result = batches[(name, b)]["result"] or {}
        texts += [t for t in result.get("records", []) if isinstance(t, str) and t.strip()]
    records += [{"id": f"{name}-{i:04d}", "workflow": name, "text": t.strip()} for i, t in enumerate(texts[:per_wf])]

ann_jobs = [((r["id"], a), (r["workflow"], r["text"])) for r in records for a in range(cfg["annotators"])]
annotations = cached("annotations.jsonl", ann_jobs, annotate_prompt)

eps = cfg["label_smoothing"]
if PILOT:
    sys.exit(0)
out = Path(cfg["data_dir"])
out.mkdir(parents=True, exist_ok=True)
splits = {"train": [], "test": []}
for name in cfg["workflows"]:
    qs = cfg["workflows"][name]["questions"]
    rows = [r for r in records if r["workflow"] == name]
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        votes = [annotations[(r["id"], a)]["result"] or {} for a in range(cfg["annotators"])]
        gold = {}
        for q, spec in qs.items():
            picks = [str(v.get(q)) for v in votes if str(v.get(q)) in spec["options"]]
            if not picks:
                break
            counts = Counter(picks)
            probs = {o: (1 - eps) * counts[o] / len(picks) + eps / len(spec["options"]) for o in spec["options"]}
            gold[q] = {"probs": probs, "label": max(probs, key=probs.get), "agreement": counts.most_common(1)[0][1] / len(picks)}
        if len(gold) < len(qs):
            continue
        split = "train" if i < cfg["train_per_workflow"] else "test"
        splits[split].append({**r, "gold": gold})
for split, rows in splits.items():
    (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{split}: {len(rows)} records")
