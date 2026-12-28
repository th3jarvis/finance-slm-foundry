"""Soft labels: independent annotator votes pooled into a smoothed distribution over the options."""

import random
from collections import Counter


def soft_label(picks: list[str], options: list[str], eps: float) -> dict:
    """Pools annotator votes into a smoothed distribution over the options."""
    counts = Counter(picks)
    probs = {o: (1 - eps) * counts[o] / len(picks) + eps / len(options) for o in options}
    return {"probs": probs, "label": max(probs, key=probs.get), "agreement": counts.most_common(1)[0][1] / len(picks)}


def assemble_records(cfg: dict, batches: dict, calls: int) -> list[dict]:
    """Flattens the teacher's record batches, keyed (workflow, batch), into numbered records per workflow."""
    per_wf = cfg["train_per_workflow"] + cfg["test_per_workflow"]
    records = []
    for name in cfg["workflows"]:
        texts = []
        for b in range(calls):
            result = batches[(name, b)]["result"] or {}
            texts += [t for t in result.get("records", []) if isinstance(t, str) and t.strip()]
        records += [
            {"id": f"{name}-{i:04d}", "workflow": name, "text": t.strip()} for i, t in enumerate(texts[:per_wf])
        ]
    return records


def build_splits(cfg: dict, records: list[dict], annotations: dict) -> dict[str, list[dict]]:
    """Soft-labels every record from its annotation passes, keyed (record id, pass), and splits each workflow's
    shuffled records into train and test. Records missing a valid vote on any question are dropped."""
    rng = random.Random(cfg["seed"])
    eps = cfg["label_smoothing"]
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
                gold[q] = soft_label(picks, spec["options"], eps)
            if len(gold) < len(qs):
                continue
            split = "train" if i < cfg["train_per_workflow"] else "test"
            splits[split].append({**r, "gold": gold})
    return splits
