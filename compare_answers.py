import json
import sys
from pathlib import Path

import yaml
from mlx_lm import generate, load

cfg = yaml.safe_load(Path("config/trial.yaml").read_text())
count = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rows = [json.loads(line)["messages"] for line in Path("data/test.jsonl").read_text().splitlines()[:count]]
answers = {}
for label, adapter in (("base", None), ("tuned", "outputs/adapter")):
    model, tok = load(cfg["mlx_model"], adapter_path=adapter)
    answers[label] = []
    for msgs in rows:
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=False)
        answers[label].append(generate(model, tok, prompt=prompt, max_tokens=200))
    del model
for i, msgs in enumerate(rows):
    print(f"\n### Question {i + 1}\n{msgs[1]['content']}\n")
    print(f"Reference: {msgs[2]['content'][:500]}\n")
    print(f"Base: {answers['base'][i]}\n")
    print(f"Tuned: {answers['tuned'][i]}")
