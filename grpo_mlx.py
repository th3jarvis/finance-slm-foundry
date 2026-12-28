"""Minimal on-policy GRPO with LoRA in MLX: sample a group of answers per question, reward the ones that reach the
FinQA reference answer, and push the model towards answers that beat their group's average. Resumes from the last save."""
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from mlx.utils import tree_flatten, tree_map
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

from finqa_scoring import correct, parse, prompt_text

eval_cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
cfg = yaml.safe_load(Path("config/grpo_local.yaml").read_text())
out = Path(cfg["adapter_dir"])
out.mkdir(parents=True, exist_ok=True)
state_path = out / "state.json"

model, tok = load(eval_cfg["mlx_model"])
model.freeze()
linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
step = 0
if state_path.exists():
    step = json.loads(state_path.read_text())["step"]
    model.load_weights(str(out / "adapters.safetensors"), strict=False)
optimizer = optim.Adam(learning_rate=cfg["learning_rate"])
sampler = make_sampler(temp=cfg["temperature"], top_p=cfg["top_p"])

rows = json.loads((Path(eval_cfg["data_dir"]) / "train.json").read_text())
random.Random(eval_cfg["seed"]).shuffle(rows)
# Questions after the ones used for distillation, so neither model has trained on them before.
rows = rows[eval_cfg["distill_candidates"] :]


def reward(text, gold):
    has_answer = any(line.lower().startswith("answer:") for line in text.strip().splitlines())
    ok = has_answer and correct(parse(text), gold, eval_cfg["rel_tolerance"])
    return float(ok) + (cfg["format_reward"] if has_answer else 0.0)


def loss_fn(model, tokens, prompt_len, advantage):
    x = mx.array(tokens)[None]
    logits = model(x[:, :-1])
    nll = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")[0]
    completion = nll[prompt_len - 1 :]
    return advantage * completion.mean()


grad_fn = nn.value_and_grad(model, loss_fn)


def save(step):
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": cfg["num_layers"], "lora_parameters": cfg["lora_parameters"],
        "model": eval_cfg["mlx_model"]}, indent=2))
    state_path.write_text(json.dumps({"step": step}))


while step < cfg["steps"]:
    t0 = time.time()
    batch = rows[step * cfg["questions_per_step"] : (step + 1) * cfg["questions_per_step"]]
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_text(r, eval_cfg["instruction"])}],
                                       add_generation_prompt=True, enable_thinking=False) for r in batch]
    flat = [p for p in prompts for _ in range(cfg["num_generations"])]
    model.eval()  # fast fused kernels for sampling
    res = batch_generate(model, tok, flat, max_tokens=eval_cfg["max_tokens"], sampler=sampler, return_token_ids=True)
    model.train()  # gated delta layers only have a backward pass in training mode
    grads, n, rewards_all = None, 0, []
    for q, row in enumerate(batch):
        idx = range(q * cfg["num_generations"], (q + 1) * cfg["num_generations"])
        rewards = np.array([reward(res.texts[i], row["qa"]["exe_ans"]) for i in idx])
        rewards_all += rewards.tolist()
        if rewards.std() < 1e-6:
            continue  # every answer scored the same, so there is nothing to learn from this group
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
        for a, i in zip(adv, idx):
            _, g = grad_fn(model, list(prompts[q]) + list(res.token_ids[i]), len(prompts[q]), float(a))
            grads = g if grads is None else tree_map(mx.add, grads, g)
            mx.eval(grads)
            n += 1
    if n:
        optimizer.update(model, tree_map(lambda g: g / n, grads))
        mx.eval(model.parameters(), optimizer.state)
    step += 1
    entry = {"step": step, "reward_mean": float(np.mean(rewards_all)), "accuracy": float(np.mean([r >= 1 for r in rewards_all])),
             "updated_sequences": n, "seconds": round(time.time() - t0, 1)}
    with open(cfg["log"], "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(entry, flush=True)
    if step % cfg["save_every"] == 0 or step == cfg["steps"]:
        save(step)
