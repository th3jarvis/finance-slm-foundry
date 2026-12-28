import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText

rows = json.loads(Path("outputs/eval_ids.json").read_text())
model = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16, device_map="mps")
total = count = 0
for r in rows:
    x, s = torch.tensor([r["ids"]], device="mps"), r["start"]
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, s - 1 : -1].float()
    total += torch.nn.functional.cross_entropy(logits, x[0, s:], reduction="sum").item()
    count += len(r["ids"]) - s
print(f"HF {sys.argv[1]} loss {total / count:.4f} tokens {count}")
