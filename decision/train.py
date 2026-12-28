"""LoRA on the small model with a soft-label loss: the model's distribution over option letters is fitted to the pooled
annotator distribution. The epoch with the lowest validation loss is kept."""
import json
import os
import random
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import yaml
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from common import letter_ids, option_logprobs_batch, prompt_ids

cfg = yaml.safe_load(Path(os.environ.get("DECISION_CONFIG", "config/decision.yaml")).read_text())
model, tok = load(cfg["student_model"])
model.freeze()
linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
model.train()  # gated delta layers only have a backward pass in training mode
records = [json.loads(line) for line in (Path(cfg["data_dir"]) / "train.jsonl").read_text().splitlines()]
random.Random(cfg["seed"]).shuffle(records)
n_val = int(len(records) * cfg["val_fraction"])


def examples(rows):
    out = []
    for r in rows:
        for q, g in r["gold"].items():
            opts = cfg["workflows"][r["workflow"]]["questions"][q]["options"]
            out.append((prompt_ids(tok, cfg, r["workflow"], r["text"], q), letter_ids(tok, len(opts)), mx.array([g["probs"][o] for o in opts])))
    return out


val, train = examples(records[:n_val]), examples(records[n_val:])
print(f"train {len(train)} questions, val {len(val)}", flush=True)


def batches(rows, size):
    """Groups examples of similar length so right-padding wastes little compute. Sorting happens inside shuffled
    windows, so each batch still mixes workflows and questions."""
    rows = list(rows)
    random.Random(cfg["seed"]).shuffle(rows)
    window = size * 16
    rows = [ex for i in range(0, len(rows), window) for ex in sorted(rows[i:i + window], key=lambda ex: len(ex[0]))]
    out = []
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        k = max(len(ex[1]) for ex in chunk)
        letters = mx.array([ex[1].tolist() + [ex[1][0].item()] * (k - len(ex[1])) for ex in chunk])
        valid = mx.array([[j < len(ex[1]) for j in range(k)] for ex in chunk])
        target = mx.array([ex[2].tolist() + [0.0] * (k - len(ex[1])) for ex in chunk])
        out.append(([ex[0] for ex in chunk], letters, valid, target))
    return out


def loss_fn(model, seqs, letters, valid, target):
    logits = mx.where(valid, option_logprobs_batch(model, seqs, letters).astype(mx.float32), -1e9)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -(target * logp).sum() / len(seqs)


grad_fn = nn.value_and_grad(model, loss_fn)
optimizer = optim.Adam(learning_rate=cfg["learning_rate"])
out = Path(cfg["adapter_dir"])
out.mkdir(parents=True, exist_ok=True)
best = float("inf")
train_batches, val_batches = batches(train, cfg["batch_size"]), batches(val, cfg["batch_size"])
for epoch in range(1, cfg["epochs"] + 1):
    random.Random(cfg["seed"] + epoch).shuffle(train_batches)
    total, grads, accum = 0.0, None, cfg["grad_accumulation"]
    for i, b in enumerate(train_batches, 1):
        loss, g = grad_fn(model, *b)
        grads = g if grads is None else tree_map(mx.add, grads, g)
        mx.eval(grads)  # evaluate now, or every accumulated graph stays alive until the update
        total += loss.item()
        if i % accum == 0 or i == len(train_batches):
            optimizer.update(model, tree_map(lambda x: x / accum, grads))
            mx.eval(model.parameters(), optimizer.state)
            grads = None
        if i % 200 == 0:
            print(f"epoch {epoch} {i}/{len(train_batches)} train loss {total / i:.4f}", flush=True)
    model.eval()  # fused kernels for the forward-only validation pass
    val_loss = sum(loss_fn(model, *b).item() * len(b[0]) for b in val_batches) / len(val)
    model.train()
    print(f"epoch {epoch}: train {total / len(train_batches):.4f}, val {val_loss:.4f}", flush=True)
    if val_loss < best:
        best = val_loss
        mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
        (out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": cfg["num_layers"],
                                                             "lora_parameters": cfg["lora_parameters"], "best_epoch": epoch}, indent=2))
print(f"best val loss {best:.4f}")
