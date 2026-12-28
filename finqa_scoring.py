import re

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def context(row):
    table = "\n".join(" | ".join(cell for cell in line) for line in row["table"])
    return " ".join(row["pre_text"]) + "\n\n" + table + "\n\n" + " ".join(row["post_text"])


def prompt_text(row, instruction):
    return f"{context(row)}\n\nQuestion: {row['qa']['question']}\n\n{instruction}"


def parse(text):
    last = [line for line in text.strip().splitlines() if line.lower().startswith("answer:")]
    tail = (last[-1] if last else text.strip().splitlines()[-1] if text.strip() else "").lower()
    if "yes" in tail:
        return "yes"
    if "no" in tail.split():
        return "no"
    found = NUMBER.findall(tail)
    return float(found[-1].replace(",", "")) if found else None


def correct(pred, gold, tol):
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred).lower() == str(gold).lower()
    if pred is None:
        return False
    # FinQA stores percentages as fractions in some answers and as whole numbers in others.
    return any(abs(p - gold) <= tol * max(abs(gold), 1e-9) for p in (pred, pred / 100, pred * 100))
