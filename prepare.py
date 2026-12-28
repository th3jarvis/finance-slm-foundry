import json
import random
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import load_dataset

cfg = yaml.safe_load(Path("config/trial.yaml").read_text())


def norm(text):
    return " ".join((text or "").lower().split())


general = {norm(r["instruction"]) for r in load_dataset(cfg["exclude_dataset"], split="train")}
source = load_dataset(cfg["dataset"], split="train")
groups = defaultdict(list)
dropped = 0
for r in source:
    question = r["instruction"].strip() + (f"\n\n{r['input'].strip()}" if r.get("input") else "")
    if norm(r["instruction"]) in general:
        dropped += 1
    elif len(question) <= cfg["max_question_chars"] and len(r["output"].strip()) >= cfg["min_answer_chars"]:
        groups[norm(question)].append((question, r["output"].strip()))

# Repeated questions stay in one split so no test question is seen in training.
keys = sorted(groups)
random.Random(cfg["seed"]).shuffle(keys)
t, v = cfg["test_examples"], cfg["valid_examples"]
splits = {
    "test": [groups[k][0] for k in keys[:t]],
    "valid": [groups[k][0] for k in keys[t : t + v]],
    "train": [pair for k in keys[t + v :] for pair in groups[k]],
}
Path("data").mkdir(exist_ok=True)
for name, pairs in splits.items():
    with open(f"data/{name}.jsonl", "w") as f:
        for q, a in pairs:
            messages = [
                {"role": "system", "content": cfg["system_prompt"]},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
            f.write(json.dumps({"messages": messages}) + "\n")
print(f"source {len(source)}, general rows removed {dropped}, unique finance questions {len(keys)}")
print({k: len(x) for k, x in splits.items()})
