"""Which FinQA rows each experiment uses. Every slice is fixed by the config's seed and counts."""

import json
import random
from pathlib import Path


def load_split(cfg: dict, split: str) -> list[dict]:
    return json.loads((Path(cfg["data_dir"]) / f"{split}.json").read_text())


def eval_rows(cfg: dict, name: str) -> list[dict]:
    """The scored questions of one eval set from the config's eval_sets, such as the first 100 dev questions."""
    spec = cfg["eval_sets"][name]
    return load_split(cfg, spec["split"])[: spec["examples"]]


def shuffled_train(cfg: dict) -> list[dict]:
    rows = load_split(cfg, "train")
    random.Random(cfg["seed"]).shuffle(rows)
    return rows


def distill_candidates(cfg: dict) -> list[tuple[str, dict]]:
    """Training questions for self- and teacher distillation, then validation questions. The first dev questions are
    the accuracy test, so validation comes from the dev rows after them."""
    dev_rows = load_split(cfg, "dev")
    held_out = cfg["eval_sets"]["dev"]["examples"]
    return [("train", r) for r in shuffled_train(cfg)[: cfg["distill_candidates"]]] + [
        ("valid", r) for r in dev_rows[held_out:][: cfg["distill_valid_candidates"]]
    ]


def unseen_train(cfg: dict) -> list[dict]:
    """Training questions after the ones used for distillation, so GRPO and ATOD see material no model trained on."""
    return shuffled_train(cfg)[cfg["distill_candidates"] :]


def write_shuffled(out: Path, split: str, kept: list, limit: int, seed: int) -> None:
    """Shuffles the kept examples with the seed and writes the first `limit` to out/<split>.jsonl."""
    random.Random(seed).shuffle(kept)
    (out / f"{split}.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept[:limit]))
