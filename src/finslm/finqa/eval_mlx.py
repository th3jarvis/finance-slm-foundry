"""finslm eval finqa (MLX): greedy answers with thinking off on one eval set, such as the first 100 dev questions."""

from pathlib import Path

from finslm.backends.mlx import chat_prompt, generate_texts, load
from finslm.finqa.data import eval_rows
from finslm.finqa.evaluate import score_rows, summary_line
from finslm.finqa.prompts import prompt_text
from finslm.jsonl import write_jsonl


def run(
    cfg: dict, split: str, adapter: str | None, label: str | None, output_dir: str | None, limit: int | None = None
) -> None:
    spec = cfg["eval_sets"][split]
    label = label or ("tuned" if adapter else "base")
    rows = eval_rows(cfg, split)[:limit]
    model, tok = load(cfg["model"], adapter_path=adapter)
    prompts = [chat_prompt(tok, prompt_text(r, cfg["instruction"])) for r in rows]
    results = score_rows(cfg, rows, generate_texts(model, tok, prompts, cfg["max_tokens"], spec["batch_size"]))
    out = Path(output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{spec['output_prefix']}_{label}.jsonl", results)
    print(summary_line(spec["split"], label, results))
