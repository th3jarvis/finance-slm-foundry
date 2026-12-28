import json
import os
from pathlib import Path

import yaml
from transformers import AutoTokenizer

cfg = yaml.safe_load(Path("config/trial.yaml").read_text())
tok = AutoTokenizer.from_pretrained(cfg["base_model"])
rows = []
for line in Path("data/test.jsonl").read_text().splitlines()[: cfg["eval_examples"]]:
    msgs = json.loads(line)["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p, f = (tok.encode(x, add_special_tokens=False) for x in (prompt, full))
    start = len(os.path.commonprefix([p, f]))
    assert start > len(p) - 5, "chat template prompt does not match the full conversation"
    rows.append({"start": start, "ids": f[:1024]})
rows = [r for r in rows if r["start"] < len(r["ids"])]
Path("outputs").mkdir(exist_ok=True)
Path("outputs/eval_ids.json").write_text(json.dumps(rows))
print("eval examples", len(rows))
