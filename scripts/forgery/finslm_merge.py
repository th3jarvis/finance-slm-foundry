"""finslm merge: folds an MLX or PEFT LoRA adapter into the base model's Hugging Face weights, so the result can be
served by vLLM or uploaded to Foundry with bring-your-own-weights. Every adapter module must match a base weight, so a
merge can never silently leave the model unchanged."""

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


def merge_peft_adapter(adapter: str | Path, out: str | Path) -> int:
    """Folds a PEFT LoRA adapter (as saved by TRL) into its base model's weights."""
    adapter, out = Path(adapter), Path(out)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    base = Path(snapshot_download(cfg["base_model_name_or_path"], allow_patterns=FILES))
    lora = load_file(adapter / "adapter_model.safetensors")
    deltas = {
        k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight": scale
        * (lora[k.replace("lora_A", "lora_B")].float() @ a.float())
        for k, a in lora.items()
        if k.endswith("lora_A.weight")
    }
    out.mkdir(parents=True, exist_ok=True)
    merged = set()
    for src in base.iterdir():
        if src.suffix != ".safetensors":
            shutil.copy(src, out / src.name)
            continue
        weights = load_file(src)
        for name in weights:
            if name in deltas:
                weights[name] = (weights[name].float() + deltas[name]).to(weights[name].dtype).contiguous()
                merged.add(name)
        save_file(weights, out / src.name, metadata={"format": "pt"})
    missing = set(deltas) - merged
    assert merged and not missing, f"adapter modules without a match in the base model: {sorted(missing)[:5]}"
    print("merged modules", len(merged))
    return len(merged)
