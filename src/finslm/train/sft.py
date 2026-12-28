"""finslm train sft: supervised LoRA with mlx_lm.lora. The experiment config is resolved (its extends chain merged)
and handed to mlx_lm unchanged, so every key is an mlx_lm.lora option."""

import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def resolved_yaml(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)


def run(cfg: dict, dry_run: bool = False) -> None:
    text = resolved_yaml(cfg)
    if dry_run:
        print(text, end="")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lora.yaml"
        path.write_text(text)
        subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "-c", str(path)], check=True)
