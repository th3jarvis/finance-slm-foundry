"""Scores a model on the decision test split: per-question accuracy, record accuracy, calibration error and soft loss."""
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from mlx_lm import load

from common import letter_ids, option_logprobs, prompt_ids

cfg = yaml.safe_load(Path(os.environ.get("DECISION_CONFIG", "config/decision.yaml")).read_text())
adapter = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "none" else None
label = sys.argv[2] if len(sys.argv) > 2 else ("tuned" if adapter else "base")
model, tok = load(cfg["student_model"], adapter_path=adapter)
records = [json.loads(line) for line in (Path(cfg["data_dir"]) / "test.jsonl").read_text().splitlines()]
conf, hits, losses, rec_ok, per_wf, rows = [], [], [], [], {}, []
for r in records:
    all_ok = True
    for q, g in r["gold"].items():
        opts = cfg["workflows"][r["workflow"]]["questions"][q]["options"]
        lp = option_logprobs(model, prompt_ids(tok, cfg, r["workflow"], r["text"], q), letter_ids(tok, len(opts)))
        p = np.array(mx.exp(lp).tolist())
        pred = opts[int(p.argmax())]
        ok = pred == g["label"]
        conf.append(p.max()); hits.append(ok); all_ok &= ok
        losses.append(-sum(g["probs"][o] * np.log(max(p[i], 1e-12)) for i, o in enumerate(opts)))
        per_wf.setdefault(r["workflow"], []).append(ok)
        rows.append({"id": r["id"], "question": q, "pred": pred, "gold": g["label"], "probs": dict(zip(opts, p.round(4).tolist()))})
    rec_ok.append(all_ok)
conf, hits = np.array(conf), np.array(hits, dtype=float)
bins = np.linspace(0, 1, cfg["ece_bins"] + 1)
ece = sum(abs(hits[m].mean() - conf[m].mean()) * m.mean() for lo, hi in zip(bins[:-1], bins[1:]) if (m := (conf > lo) & (conf <= hi)).any())
summary = {"label": label, "accuracy": round(hits.mean(), 4), "record_accuracy": round(float(np.mean(rec_ok)), 4), "ece": round(float(ece), 4),
           "soft_loss": round(float(np.mean(losses)), 4), "per_workflow": {k: round(float(np.mean(v)), 4) for k, v in per_wf.items()},
           "questions": len(hits), "records": len(rec_ok)}
Path(f"outputs/decision_eval_{label}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
Path(f"outputs/decision_eval_{label}.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
