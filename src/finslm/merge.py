"""finslm merge: folds an MLX LoRA adapter into the base model's Hugging Face weights, so the result can be served by
vLLM or uploaded to Foundry with bring-your-own-weights."""

import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

FILES = [
    "model*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
]


def merge_adapter(base_repo: str, adapter: str | Path, out: str | Path) -> int:
    base = Path(snapshot_download(base_repo, allow_patterns=FILES))
    adapter, out = Path(adapter), Path(out)
    scale = json.loads((adapter / "adapter_config.json").read_text())["lora_parameters"]["scale"]
    # MLX and Hugging Face name the text layers differently.
    lora = {
        k.replace("language_model.model.", "model.language_model.", 1): v
        for k, v in load_file(adapter / "adapters.safetensors").items()
    }
    out.mkdir(parents=True, exist_ok=True)
    merged = set()
    for src in base.iterdir():
        if src.suffix != ".safetensors":
            shutil.copy(src, out / src.name)
            continue
        weights = load_file(src)
        for name in weights:
            key = name.removesuffix(".weight")
            if f"{key}.lora_a" in lora:
                delta = scale * (lora[f"{key}.lora_a"] @ lora[f"{key}.lora_b"]).T
                weights[name] = (weights[name].float() + delta).to(weights[name].dtype).contiguous()
                merged.add(key)
        save_file(weights, out / src.name, metadata={"format": "pt"})
    missing = {k.removesuffix(".lora_a") for k in lora if k.endswith(".lora_a")} - merged
    assert merged and not missing, f"layers without a match in the base model: {sorted(missing)[:5]}"
    print("merged layers", len(merged))
    return len(merged)
