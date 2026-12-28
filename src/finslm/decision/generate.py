"""finslm prepare decision: builds the synthetic finance decision dataset. The teacher writes varied records, then
several independent annotation passes per record are pooled into soft labels. Every call is cached, so a rerun only
asks for what is missing. --pilot asks for one batch per workflow into a separate cache, to check quality and cost."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import BadRequestError, OpenAI

from finslm.decision.labels import assemble_records, build_splits
from finslm.decision.prompts import annotation_request, record_request
from finslm.jsonl import load_keyed


def run(cfg: dict, pilot: bool = False) -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    cache_dir = Path(cfg["pilot_cache_dir"] if pilot else cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    def chat(prompt):
        resp = client.chat.completions.create(
            model=cfg["teacher_model"],
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content), resp.usage

    def cached(name, jobs, fn):
        """jobs are (key, payload); results are appended as they arrive."""
        path = cache_dir / name
        done = load_keyed(path)
        pending = [j for j in jobs if tuple(j[0]) not in done]
        print(f"{path.name}: {len(done)} cached, {len(pending)} to ask", flush=True)

        def call(job):
            key, payload = job
            try:
                result, usage = fn(payload)
                return {
                    "key": list(key),
                    "result": result,
                    "tokens_in": usage.prompt_tokens,
                    "tokens_out": usage.completion_tokens,
                }
            except (BadRequestError, json.JSONDecodeError) as e:
                return {"key": list(key), "result": None, "error": str(e)[:200], "tokens_in": 0, "tokens_out": 0}

        with path.open("a") as f, ThreadPoolExecutor(cfg["concurrency"]) as pool:
            for i, rec in enumerate(pool.map(call, pending), 1):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[tuple(rec["key"])] = rec
                if i % 200 == 0:
                    print(f"{i}/{len(pending)}", flush=True)
        tokens_in = sum(r["tokens_in"] for r in done.values())
        tokens_out = sum(r["tokens_out"] for r in done.values())
        print(f"{path.name}: tokens in {tokens_in}, out {tokens_out}", flush=True)
        return done

    per_wf = cfg["train_per_workflow"] + cfg["test_per_workflow"]
    calls = 1 if pilot else -(-per_wf // cfg["records_per_call"])
    rec_jobs = [((name, b), (name, b)) for name in cfg["workflows"] for b in range(calls)]
    batches = cached("records.jsonl", rec_jobs, lambda payload: chat(record_request(cfg, *payload)))

    records = assemble_records(cfg, batches, calls)

    ann_jobs = [((r["id"], a), (r["workflow"], r["text"])) for r in records for a in range(cfg["annotators"])]
    annotations = cached("annotations.jsonl", ann_jobs, lambda payload: chat(annotation_request(cfg, *payload)))

    if pilot:
        return
    out = Path(cfg["data_dir"])
    out.mkdir(parents=True, exist_ok=True)
    splits = build_splits(cfg, records, annotations)
    for split, rows in splits.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{split}: {len(rows)} records")
