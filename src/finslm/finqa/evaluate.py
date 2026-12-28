"""Scoring generated FinQA answers. The model-specific runners are eval_mlx (Apple Silicon) and eval_vllm (GPU)."""

from finslm.finqa.scoring import correct, parse


def score_rows(cfg: dict, rows: list[dict], texts: list[str]) -> list[dict]:
    results = []
    for row, out in zip(rows, texts, strict=True):
        pred, gold = parse(out), row["qa"]["exe_ans"]
        ok = correct(pred, gold, cfg["rel_tolerance"])
        results.append({"id": row["id"], "gold": gold, "pred": pred, "ok": ok, "output": out})
    return results


def summary_line(split: str, label: str, results: list[dict]) -> str:
    right = sum(r["ok"] for r in results)
    unparsed = sum(r["pred"] is None for r in results)
    pct = 100 * right / len(results)
    return f"FinQA {split} {label}: {right}/{len(results)} correct ({pct:.1f}%), unparsed {unparsed}"
