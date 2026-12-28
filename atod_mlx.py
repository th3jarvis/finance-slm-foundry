"""Single-turn ATOD (annealed on-policy distillation plus GRPO) in MLX. The small student samples a group of answers
per FinQA question; the frozen larger teacher scores each sampled token. Per-token advantage:
    A_t = kappa(s) * (log p_teacher(a_t) - log p_student(a_t)) + rho(s) * A_grpo
where A_grpo is the group-normalised correctness reward. kappa anneals down and rho up over anneal_steps.
Teacher and student share the Qwen3.5 tokenizer, so tokens line up one to one. Resumes from the last save."""
import json
import os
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
cfg = yaml.safe_load(Path(os.environ.get("ATOD_CONFIG", "config/atod.yaml")).read_text())
out = Path(cfg["adapter_dir"])
out.mkdir(parents=True, exist_ok=True)
state_path = out / "state.json"

teacher, teacher_tok = load(eval_cfg["mlx_model"])
teacher.eval()
model, tok = load(cfg["student_model"])
assert len(tok.vocab) == len(teacher_tok.vocab), "teacher and student must share a tokenizer"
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
# Same unseen slice as the GRPO run, after the questions used for distillation.
rows = rows[eval_cfg["distill_candidates"] :]


def reward(text, gold):
    has_answer = any(line.lower().startswith("answer:") for line in text.strip().splitlines())
    ok = has_answer and correct(parse(text), gold, eval_cfg["rel_tolerance"])
    return float(ok) + (cfg["format_reward"] if has_answer else 0.0)


def token_logprobs(m, tokens, prompt_len):
    x = mx.array(tokens)[None]
    logits = m(x[:, :-1]).astype(mx.float32)
    return (-nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")[0])[prompt_len - 1 :]


def loss_fn(model, tokens, prompt_len, advantages):
    return -(advantages * token_logprobs(model, tokens, prompt_len)).mean()


grad_fn = nn.value_and_grad(model, loss_fn)


def save(step):
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": cfg["num_layers"], "lora_parameters": cfg["lora_parameters"],
        "model": cfg["student_model"]}, indent=2))
    state_path.write_text(json.dumps({"step": step}))


while step < cfg["steps"]:
    t0 = time.time()
    p = min(step / cfg["anneal_steps"], 1.0)
    kappa = cfg["kappa_init"] - (cfg["kappa_init"] - cfg["kappa_min"]) * p
    rho = cfg["rho_init"] + (cfg["rho_max"] - cfg["rho_init"]) * p
    batch = rows[step * cfg["questions_per_step"] : (step + 1) * cfg["questions_per_step"]]
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_text(r, eval_cfg["instruction"])}],
                                       add_generation_prompt=True, enable_thinking=False) for r in batch]
    flat = [pr for pr in prompts for _ in range(cfg["num_generations"])]
    model.eval()  # fast fused kernels for sampling
    res = batch_generate(model, tok, flat, max_tokens=eval_cfg["max_tokens"], sampler=sampler, return_token_ids=True)
    grads, n, rewards_all, gaps = None, 0, [], []
    for q, row in enumerate(batch):
        idx = list(range(q * cfg["num_generations"], (q + 1) * cfg["num_generations"]))
        rewards = np.array([reward(res.texts[i], row["qa"]["exe_ans"]) for i in idx])
        rewards_all += rewards.tolist()
        grpo_adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4) if rewards.std() > 1e-6 else np.zeros_like(rewards)
        for a, i in zip(grpo_adv, idx):
            tokens = list(prompts[q]) + list(res.token_ids[i])
            if len(res.token_ids[i]) == 0:
                continue
            model.eval()
            lt = token_logprobs(teacher, tokens, len(prompts[q]))
            ls = token_logprobs(model, tokens, len(prompts[q]))
            gap = lt - ls
            gaps.append(gap.mean().item())
            adv = mx.stop_gradient(kappa * gap + rho * float(a))
            model.train()  # gated delta layers only have a backward pass in training mode
            _, g = grad_fn(model, tokens, len(prompts[q]), adv)
            grads = g if grads is None else tree_map(mx.add, grads, g)
            mx.eval(grads)
            n += 1
    if n:
        optimizer.update(model, tree_map(lambda g: g / n, grads))
        mx.eval(model.parameters(), optimizer.state)
    step += 1
    entry = {"step": step, "kappa": round(kappa, 3), "rho": round(rho, 3), "reward_mean": float(np.mean(rewards_all)),
             "accuracy": float(np.mean([r >= 1 for r in rewards_all])), "teacher_gap": float(np.mean(gaps)) if gaps else None,
             "updated_sequences": n, "seconds": round(time.time() - t0, 1)}
    with open(cfg["log"], "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(entry, flush=True)
    if step % cfg["save_every"] == 0 or step == cfg["steps"]:
        save(step)
