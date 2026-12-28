"""Scores models with vLLM on the first FinQA dev and test questions, greedy, thinking off, the same settings as the
local evaluation. Usage: eval_vllm.py <out_dir> <label>=<model_path> [<label>=<model_path> ...]"""
import json
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from finqa_scoring import correct, parse, prompt_text

def main():
    cfg = yaml.safe_load(Path("config/grpo.yaml").read_text())
    eval_cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
    data_dir, out = Path("data/finqa"), Path(sys.argv[1])
    rows = {s: json.loads((data_dir / f"{s}.json").read_text()) for s in ("dev", "test")}
    eval_rows = rows["dev"][: cfg["eval_dev_examples"]] + rows["test"][: cfg["eval_test_examples"]]
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path)
        msgs = [[{"role": "user", "content": prompt_text(r, eval_cfg["instruction"])}] for r in eval_rows]
        prompts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False) for m in msgs]
        llm = LLM(path, max_model_len=4096, gpu_memory_utilization=0.85)
        texts = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=eval_cfg["max_tokens"]))]
        oks = [correct(parse(t), r["qa"]["exe_ans"], eval_cfg["rel_tolerance"]) for t, r in zip(texts, eval_rows)]
        (out / f"eval_{label}.jsonl").write_text("".join(json.dumps({"id": r["id"], "ok": o, "output": t}) + "\n" for r, o, t in zip(eval_rows, oks, texts)))
        summary[label] = {"dev": sum(oks[: cfg["eval_dev_examples"]]), "test": sum(oks[cfg["eval_dev_examples"] :]), "total": sum(oks)}
        summary_path.write_text(json.dumps(summary, indent=2))
        print(label, summary[label], flush=True)
        del llm


if __name__ == "__main__":
    # vLLM starts its engine in a spawned process, which re-imports this module.
    main()
