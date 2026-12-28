"""MLX helpers on Apple Silicon: chat prompts with thinking off, greedy or sampled generation, LoRA adapters."""

import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import batch_generate, generate, load
from mlx_lm.tuner.utils import linear_to_lora_layers

__all__ = ["add_lora", "chat_prompt", "generate_texts", "load", "save_adapter"]


def chat_prompt(tok, content: str) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, enable_thinking=False
    )


def generate_texts(
    model, tok, prompts: list, max_tokens: int, batch_size: int | None = None, sampler=None
) -> list[str]:
    """One prompt at a time with generate() when batch_size is None, otherwise batch_generate() in chunks."""
    if batch_size is None:
        return [generate(model, tok, prompt=p, max_tokens=max_tokens) for p in prompts]
    texts = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        texts += batch_generate(model, tok, chunk, max_tokens=max_tokens, sampler=sampler).texts
    return texts


def add_lora(model, num_layers: int, lora_parameters: dict) -> None:
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_parameters)


def save_adapter(model, out: Path, config: dict) -> None:
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
