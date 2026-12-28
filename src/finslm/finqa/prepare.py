"""finslm prepare finqa: FinQA programs replayed as worked steps, written as chat-format training and validation data
for mlx_lm.lora."""

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from finslm.finqa.data import load_split
from finslm.finqa.program import worked_steps
from finslm.finqa.prompts import prompt_text


def example(row: dict, instruction: str) -> dict | None:
    steps = worked_steps(row)
    if steps is None:
        return None
    user = prompt_text(row, instruction)
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": steps}]}


def run(cfg: dict) -> None:
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    def fits(e):
        # Truncation would cut off the answer at the end, so long examples are dropped instead.
        return len(tok.encode(tok.apply_chat_template(e["messages"], tokenize=False))) <= cfg["max_seq_length"]

    train_rows, dev_rows = load_split(cfg, "train"), load_split(cfg, "dev")
    train = [e for e in (example(r, cfg["instruction"]) for r in train_rows) if e and fits(e)]
    random.Random(cfg["seed"]).shuffle(train)
    # The first dev rows are kept for the accuracy test, so validation uses the rows after them.
    held_out = cfg["eval_sets"]["dev"]["examples"]
    valid = [e for e in (example(r, cfg["instruction"]) for r in dev_rows[held_out:]) if e and fits(e)]
    valid = valid[: cfg["valid_examples"]]
    out = Path(cfg["train_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train[: cfg["train_examples"]]), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    written = min(len(train), cfg["train_examples"])
    print(f"train usable {len(train)}/{len(train_rows)}, written {written}; valid {len(valid)}")
