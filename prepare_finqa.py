import json
import random
import re
from pathlib import Path

import yaml
from transformers import AutoTokenizer

cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
SYMBOLS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
STEP = re.compile(r"(\w+)\(([^)]*)\)")


def context(row):
    table = "\n".join(" | ".join(cell for cell in line) for line in row["table"])
    return " ".join(row["pre_text"]) + "\n\n" + table + "\n\n" + " ".join(row["post_text"])


def fmt(x):
    if isinstance(x, str):
        return x
    return f"{x:,.0f}" if abs(x) >= 1000 and float(x).is_integer() else f"{round(x, 5):g}"


def value(arg, results):
    arg = arg.strip()
    if arg.startswith("#"):
        return results[int(arg[1:])]
    if arg.startswith("const_"):
        return -1.0 if arg == "const_m1" else float(arg[6:])
    return float(arg.replace(",", "").replace("%", ""))


def table_row(table, name):
    for line in table:
        if line[0].strip().lower() == name.strip().lower():
            nums = []
            for cell in line[1:]:
                found = re.findall(r"-?\d[\d,]*\.?\d*", cell.replace("(", "-").replace("$", ""))
                if found:
                    nums.append(float(found[0].replace(",", "")))
            return nums
    raise ValueError(name)


def worked_steps(row):
    """Turn the FinQA program into numbered steps; returns None if it cannot be replayed exactly."""
    results, lines = [], []
    for i, (op, args) in enumerate(STEP.findall(row["qa"]["program"]), 1):
        parts = [a.strip() for a in args.split(",")]
        if op in SYMBOLS:
            a, b = (value(p, results) for p in parts)
            res = {"add": a + b, "subtract": a - b, "multiply": a * b, "divide": a / b if b else None}[op]
            if res is None:
                return None
            lines.append(f"Step {i}: {fmt(a)} {SYMBOLS[op]} {fmt(b)} = {fmt(res)}")
        elif op == "exp":
            a, b = (value(p, results) for p in parts)
            res = a**b
            lines.append(f"Step {i}: {fmt(a)} ^ {fmt(b)} = {fmt(res)}")
        elif op == "greater":
            a, b = (value(p, results) for p in parts)
            res = "yes" if a > b else "no"
            lines.append(f"Step {i}: is {fmt(a)} greater than {fmt(b)}? {res}")
        elif op.startswith("table_"):
            nums = table_row(row["table"], parts[0])
            kind = op.removeprefix("table_")
            res = {"sum": sum(nums), "average": sum(nums) / len(nums), "max": max(nums), "min": min(nums)}[kind]
            lines.append(f"Step {i}: {kind} of the '{parts[0]}' row ({', '.join(fmt(n) for n in nums)}) = {fmt(res)}")
        else:
            return None
        results.append(res)
    gold = row["qa"]["exe_ans"]
    final = results[-1] if results else None
    if isinstance(gold, str) or isinstance(final, str):
        ok = str(final).lower() == str(gold).lower()
    else:
        ok = final is not None and abs(final - gold) <= 1e-3 * max(abs(gold), 1)
    if not ok:
        return None
    question = row["qa"]["question"].lower()
    asks_percent = "percent" in question or "%" in question
    if asks_percent and not isinstance(gold, str) and abs(gold) <= 1 and "const_100" not in row["qa"]["program"]:
        # FinQA stores many percentages as fractions; the prompt asks for a percentage.
        lines.append(f"As a percentage: {fmt(gold)} * 100 = {fmt(gold * 100)}")
        gold = gold * 100
    return "\n".join(lines) + f"\nAnswer: {fmt(gold)}"


def example(row):
    steps = worked_steps(row)
    if steps is None:
        return None
    user = f"{context(row)}\n\nQuestion: {row['qa']['question']}\n\n{cfg['instruction']}"
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": steps}]}


tok = AutoTokenizer.from_pretrained(cfg["mlx_model"])


def fits(e):
    # Truncation would cut off the answer at the end, so long examples are dropped instead.
    return len(tok.encode(tok.apply_chat_template(e["messages"], tokenize=False))) <= cfg["max_seq_length"]


data = Path(cfg["data_dir"])
train_rows = json.loads((data / "train.json").read_text())
dev_rows = json.loads((data / "dev.json").read_text())
train = [e for e in map(example, train_rows) if e and fits(e)]
random.Random(cfg["seed"]).shuffle(train)
# The first eval_examples dev rows are kept for the accuracy test, so validation uses the rows after them.
valid = [e for e in map(example, dev_rows[cfg["eval_examples"] :]) if e and fits(e)][: cfg["valid_examples"]]
out = Path(cfg["train_dir"])
out.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", train[: cfg["train_examples"]]), ("valid", valid)):
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"train usable {len(train)}/{len(train_rows)}, written {min(len(train), cfg['train_examples'])}; valid {len(valid)}")
