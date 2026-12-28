import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

rows = json.loads(Path("outputs/eval_ids.json").read_text())
model, _ = load(sys.argv[1], adapter_path=sys.argv[2] if len(sys.argv) > 2 else None)
total = count = 0
for r in rows:
    x, s = mx.array([r["ids"]]), r["start"]
    total += nn.losses.cross_entropy(model(x)[0, s - 1 : -1].astype(mx.float32), x[0, s:], reduction="sum").item()
    count += len(r["ids"]) - s
print(f"MLX {'tuned' if len(sys.argv) > 2 else 'base'} loss {total / count:.4f} tokens {count}")
