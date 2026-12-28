"""finslm eval finqa --backend vllm: scores a model or merged checkpoint on the dev and test eval sets together with
vLLM on a GPU, greedy, thinking off, the same settings as the MLX evaluation. Results accumulate in summary.json."""

import json
from pathlib import Path

from transformers import AutoTokenizer

from finslm.backends.vllm import greedy_texts
from finslm.finqa.data import eval_rows
from finslm.finqa.prompts import messages
from finslm.finqa.scoring import correct, parse
from finslm.jsonl import write_jsonl


def score(cfg: dict, model_path: str, label: str, out: Path) -> dict:
    """Returns {"dev": n, "test": n, "total": n} and writes the per-question results to out/eval_<label>.jsonl."""
    dev, test = eval_rows(cfg, "dev"), eval_rows(cfg, "test")
    rows = dev + test
    tok = AutoTokenizer.from_pretrained(model_path)
    prompts = [
        tok.apply_chat_template(
            messages(r, cfg["instruction"]), add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        for r in rows
    ]
    texts = greedy_texts(
        model_path,
        prompts,
        cfg["max_tokens"],
        cfg["eval_vllm_max_model_len"],
        cfg["eval_vllm_gpu_memory_utilization"],
    )
    oks = [correct(parse(t), r["qa"]["exe_ans"], cfg["rel_tolerance"]) for t, r in zip(texts, rows, strict=True)]
    write_jsonl(
        out / f"eval_{label}.jsonl",
        ({"id": r["id"], "ok": o, "output": t} for r, o, t in zip(rows, oks, texts, strict=True)),
    )
    return {"dev": sum(oks[: len(dev)]), "test": sum(oks[len(dev) :]), "total": sum(oks)}


def run(cfg: dict, model_path: str | None, label: str | None, output_dir: str | None) -> None:
    model_path = model_path or cfg["model"]
    label = label or "base"
    out = Path(output_dir or cfg.get("run_dir") or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary[label] = score(cfg, model_path, label, out)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(label, summary[label], flush=True)
