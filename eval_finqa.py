import json
import sys
from pathlib import Path

import yaml
from mlx_lm import generate, load

from finqa_scoring import correct, parse, prompt_text

cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
rows = json.loads((Path(cfg["data_dir"]) / f"{cfg['eval_split']}.json").read_text())[: cfg["eval_examples"]]
adapter = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "none" else None
label = sys.argv[2] if len(sys.argv) > 2 else ("tuned" if adapter else "base")
# An optional third argument scores a different base model, such as the 0.8B one, with the same questions.
model, tok = load(sys.argv[3] if len(sys.argv) > 3 else cfg["mlx_model"], adapter_path=adapter)
results = []
for row in rows:
    msgs = [{"role": "user", "content": prompt_text(row, cfg["instruction"])}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    out = generate(model, tok, prompt=prompt, max_tokens=cfg["max_tokens"])
    pred, gold = parse(out), row["qa"]["exe_ans"]
    results.append({"id": row["id"], "gold": gold, "pred": pred, "ok": correct(pred, gold, cfg["rel_tolerance"]), "output": out})
Path("outputs").mkdir(exist_ok=True)
Path(f"outputs/finqa_{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
right = sum(r["ok"] for r in results)
print(f"FinQA {cfg['eval_split']} {label}: {right}/{len(results)} correct ({100 * right / len(results):.1f}%), unparsed {sum(r['pred'] is None for r in results)}")
