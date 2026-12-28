"""Exits 0 only if the tuned adapter beats the base model on the 100 dev and 300 test questions combined."""
import json
import sys
from pathlib import Path


def right(name):
    return sum(json.loads(line)["ok"] for line in Path(f"outputs/{name}.jsonl").read_text().splitlines())


base = right("finqa_base") + right("finqa_test_base")
tuned = right("finqa_teacher_luna") + right("finqa_test_teacher_luna")
print(f"base {base}/400, teacher_luna {tuned}/400")
sys.exit(0 if tuned > base else 1)
