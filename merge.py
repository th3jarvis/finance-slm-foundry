import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

FILES = [
    "model*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "preprocessor_config.json", "video_preprocessor_config.json",
]
base = Path(snapshot_download(sys.argv[1], allow_patterns=FILES))
adapter, out = Path(sys.argv[2]), Path(sys.argv[3])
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
