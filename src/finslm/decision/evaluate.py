"""finslm eval decision: scores a model on the decision test split with MLX. Writes per-question probabilities and a
summary with question accuracy, whole-record accuracy, calibration error and soft loss."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from finslm.backends.mlx import load
from finslm.decision.metrics import soft_loss, summarise
from finslm.decision.mlx_ops import letter_ids, option_logprobs, prompt_ids
from finslm.decision.prompts import question_options, questions
from finslm.jsonl import read_jsonl, write_jsonl


def run(cfg: dict, adapter: str | None, label: str | None, limit: int | None, output_dir: str | None) -> dict:
    label = label or ("tuned" if adapter else "base")
    model, tok = load(cfg["model"], adapter_path=adapter)
    records = read_jsonl(Path(cfg["data_dir"]) / "test.jsonl")
    scored, rows = [], []
    for r, q, g in questions(records, limit):
        opts = question_options(cfg, r["workflow"], q)
        lp = option_logprobs(model, prompt_ids(tok, cfg, r["workflow"], r["text"], q), letter_ids(tok, len(opts)))
        p = np.array(mx.exp(lp).tolist())
        pred = opts[int(p.argmax())]
        ok = pred == g["label"]
        loss = soft_loss(g["probs"], opts, p)
        scored.append({"id": r["id"], "workflow": r["workflow"], "ok": ok, "conf": p.max(), "loss": loss})
        probs = dict(zip(opts, p.round(4).tolist(), strict=True))
        rows.append({"id": r["id"], "question": q, "pred": pred, "gold": g["label"], "probs": probs})
    summary = summarise(label, scored, cfg["ece_bins"])
    out = Path(output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"decision_eval_{label}.jsonl", rows)
    (out / f"decision_eval_{label}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return summary
