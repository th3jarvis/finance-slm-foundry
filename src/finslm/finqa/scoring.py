"""Reading the final answer from a model's reply and scoring it against the FinQA reference."""

import re

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def parse(text: str) -> str | float | None:
    last = [line for line in text.strip().splitlines() if line.lower().startswith("answer:")]
    tail = (last[-1] if last else text.strip().splitlines()[-1] if text.strip() else "").lower()
    if "yes" in tail:
        return "yes"
    if "no" in tail.split():
        return "no"
    found = NUMBER.findall(tail)
    return float(found[-1].replace(",", "")) if found else None


def correct(pred, gold, tol: float) -> bool:
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred).lower() == str(gold).lower()
    if pred is None:
        return False
    # FinQA stores percentages as fractions in some answers and as whole numbers in others.
    return any(abs(p - gold) <= tol * max(abs(gold), 1e-9) for p in (pred, pred / 100, pred * 100))


def has_answer_line(text: str) -> bool:
    # Answers cut off by max_tokens fall back to the last line in parse(), so training data requires an explicit answer.
    return any(line.lower().startswith("answer:") for line in text.strip().splitlines())


def reward(text: str, gold, tol: float, format_reward: float) -> float:
    """1 for a correct answer on an explicit answer line, plus a small bonus for having that line at all."""
    has_answer = has_answer_line(text)
    ok = has_answer and correct(parse(text), gold, tol)
    return float(ok) + (format_reward if has_answer else 0.0)
