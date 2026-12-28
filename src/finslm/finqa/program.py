"""Replays a FinQA program (add, subtract, table_sum, ...) as numbered worked steps for supervised training."""

import re

SYMBOLS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
STEP = re.compile(r"(\w+)\(([^)]*)\)")


def fmt(x) -> str:
    if isinstance(x, str):
        return x
    return f"{x:,.0f}" if abs(x) >= 1000 and float(x).is_integer() else f"{round(x, 5):g}"


def value(arg: str, results: list) -> float:
    arg = arg.strip()
    if arg.startswith("#"):
        return results[int(arg[1:])]
    if arg.startswith("const_"):
        return -1.0 if arg == "const_m1" else float(arg[6:])
    return float(arg.replace(",", "").replace("%", ""))


def table_row(table: list, name: str) -> list[float]:
    for line in table:
        if line[0].strip().lower() == name.strip().lower():
            nums = []
            for cell in line[1:]:
                found = re.findall(r"-?\d[\d,]*\.?\d*", cell.replace("(", "-").replace("$", ""))
                if found:
                    nums.append(float(found[0].replace(",", "")))
            return nums
    raise ValueError(name)


def worked_steps(row: dict) -> str | None:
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
