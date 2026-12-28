"""Decision metrics: question accuracy, whole-record accuracy, expected calibration error and soft-label loss."""

from itertools import pairwise

import numpy as np


def soft_loss(gold_probs: dict, options: list[str], p) -> float:
    """Cross-entropy of the predicted option distribution p against the pooled annotator distribution."""
    return -sum(gold_probs[o] * np.log(max(p[i], 1e-12)) for i, o in enumerate(options))


def expected_calibration_error(conf, hits, n_bins: int) -> float:
    """Equal-width confidence bins over (0, 1]; each bin's |accuracy - confidence| is weighted by its share of the
    questions."""
    conf, hits = np.asarray(conf), np.asarray(hits, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    return sum(
        abs(hits[m].mean() - conf[m].mean()) * m.mean()
        for lo, hi in pairwise(bins)
        if (m := (conf > lo) & (conf <= hi)).any()
    )


def record_accuracy(rows: list[dict]) -> float:
    """Share of records whose every question was answered correctly; rows carry "id" (the record) and "ok"."""
    by_record: dict[str, bool] = {}
    for x in rows:
        by_record[x["id"]] = by_record.get(x["id"], True) and x["ok"]
    return float(np.mean(list(by_record.values())))


def summarise(label: str, rows: list[dict], n_bins: int) -> dict:
    """rows carry id, workflow, ok, conf and loss for each question."""
    hits = np.array([x["ok"] for x in rows], dtype=float)
    conf = np.array([x["conf"] for x in rows])
    per_wf: dict[str, list[bool]] = {}
    for x in rows:
        per_wf.setdefault(x["workflow"], []).append(x["ok"])
    return {
        "label": label,
        "accuracy": round(hits.mean(), 4),
        "record_accuracy": round(record_accuracy(rows), 4),
        "ece": round(float(expected_calibration_error(conf, hits, n_bins)), 4),
        "soft_loss": round(float(np.mean([x["loss"] for x in rows])), 4),
        "per_workflow": {k: round(float(np.mean(v)), 4) for k, v in per_wf.items()},
        "questions": len(hits),
        "records": len({x["id"] for x in rows}),
    }
