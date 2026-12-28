"""On-policy FinQA training with LoRA in MLX. Both trainers sample a group of answers per question from the current
model, reward the ones that reach the FinQA reference answer, and resume from the last save.

grpo-mlx  minimal GRPO: push the model towards answers that beat their group's average.
atod-mlx  single-turn ATOD (annealed on-policy distillation plus GRPO): a frozen larger teacher scores every sampled
          token, and the per-token advantage is
              A_t = kappa(s) * (log p_teacher(a_t) - log p_student(a_t)) + rho(s) * A_grpo
          where kappa anneals down and rho up over anneal_steps. Teacher and student must share a tokenizer."""

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map
from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_sampler

from finslm.backends.mlx import add_lora, chat_prompt, load, save_adapter
from finslm.finqa.data import unseen_train
from finslm.finqa.prompts import prompt_text
from finslm.finqa.scoring import reward
from finslm.schedule import group_advantages, kappa_rho


class Run:
    """Shared set-up: the LoRA student, resume state, optimiser, sampler and the unseen training questions."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.out = Path(cfg["adapter_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.model, self.tok = load(cfg["model"])
        add_lora(self.model, cfg["num_layers"], cfg["lora_parameters"])
        self.step = 0
        if self.state_path.exists():
            self.step = json.loads(self.state_path.read_text())["step"]
            self.model.load_weights(str(self.out / "adapters.safetensors"), strict=False)
        self.optimizer = optim.Adam(learning_rate=cfg["learning_rate"])
        self.sampler = make_sampler(temp=cfg["temperature"], top_p=cfg["top_p"])
        self.rows = unseen_train(cfg)

    def rollout(self):
        """Prompts for this step's questions and a group of sampled completions per question."""
        cfg = self.cfg
        batch = self.rows[self.step * cfg["questions_per_step"] : (self.step + 1) * cfg["questions_per_step"]]
        prompts = [chat_prompt(self.tok, prompt_text(r, cfg["instruction"])) for r in batch]
        flat = [p for p in prompts for _ in range(cfg["num_generations"])]
        self.model.eval()  # fast fused kernels for sampling
        res = batch_generate(
            self.model, self.tok, flat, max_tokens=cfg["max_tokens"], sampler=self.sampler, return_token_ids=True
        )
        return batch, prompts, res

    def group(self, q: int, row: dict, res) -> tuple[list[int], np.ndarray]:
        cfg = self.cfg
        idx = list(range(q * cfg["num_generations"], (q + 1) * cfg["num_generations"]))
        gold = row["qa"]["exe_ans"]
        rewards = np.array([reward(res.texts[i], gold, cfg["rel_tolerance"], cfg["format_reward"]) for i in idx])
        return idx, rewards

    def update(self, grads, n: int) -> None:
        if n:
            self.optimizer.update(self.model, tree_map(lambda g: g / n, grads))
            mx.eval(self.model.parameters(), self.optimizer.state)

    def finish_step(self, entry: dict) -> None:
        self.step += 1
        entry = {"step": self.step, **entry}
        with open(self.cfg["log"], "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(entry, flush=True)
        if self.step % self.cfg["save_every"] == 0 or self.step == self.cfg["steps"]:
            self.save()

    def save(self) -> None:
        cfg = self.cfg
        adapter_config = {
            "fine_tune_type": "lora",
            "num_layers": cfg["num_layers"],
            "lora_parameters": cfg["lora_parameters"],
            "model": cfg["model"],
        }
        save_adapter(self.model, self.out, adapter_config)
        self.state_path.write_text(json.dumps({"step": self.step}))


def accumulate(grads, g):
    grads = g if grads is None else tree_map(mx.add, grads, g)
    mx.eval(grads)  # evaluate now, or every accumulated graph stays alive until the update
    return grads


def run_grpo(cfg: dict) -> None:
    run = Run(cfg)

    def loss_fn(model, tokens, prompt_len, advantage):
        x = mx.array(tokens)[None]
        logits = model(x[:, :-1])
        nll = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")[0]
        completion = nll[prompt_len - 1 :]
        return advantage * completion.mean()

    grad_fn = nn.value_and_grad(run.model, loss_fn)
    while run.step < cfg["steps"]:
        t0 = time.time()
        batch, prompts, res = run.rollout()
        run.model.train()  # gated delta layers only have a backward pass in training mode
        grads, n, rewards_all = None, 0, []
        for q, row in enumerate(batch):
            idx, rewards = run.group(q, row, res)
            rewards_all += rewards.tolist()
            if rewards.std() < 1e-6:
                continue  # every answer scored the same, so there is nothing to learn from this group
            for a, i in zip(group_advantages(rewards), idx, strict=True):
                _, g = grad_fn(run.model, list(prompts[q]) + list(res.token_ids[i]), len(prompts[q]), float(a))
                grads = accumulate(grads, g)
                n += 1
        run.update(grads, n)
        run.finish_step(
            {
                "reward_mean": float(np.mean(rewards_all)),
                "accuracy": float(np.mean([r >= 1 for r in rewards_all])),
                "updated_sequences": n,
                "seconds": round(time.time() - t0, 1),
            }
        )


def token_logprobs(m, tokens, prompt_len):
    x = mx.array(tokens)[None]
    logits = m(x[:, :-1]).astype(mx.float32)
    return (-nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")[0])[prompt_len - 1 :]


def run_atod(cfg: dict) -> None:
    teacher, teacher_tok = load(cfg["teacher_model"])
    teacher.eval()
    run = Run(cfg)
    assert len(run.tok.vocab) == len(teacher_tok.vocab), "teacher and student must share a tokenizer"

    def loss_fn(model, tokens, prompt_len, advantages):
        return -(advantages * token_logprobs(model, tokens, prompt_len)).mean()

    grad_fn = nn.value_and_grad(run.model, loss_fn)
    while run.step < cfg["steps"]:
        t0 = time.time()
        kappa, rho = kappa_rho(cfg, run.step)
        batch, prompts, res = run.rollout()
        grads, n, rewards_all, gaps = None, 0, [], []
        for q, row in enumerate(batch):
            idx, rewards = run.group(q, row, res)
            rewards_all += rewards.tolist()
            grpo_adv = group_advantages(rewards) if rewards.std() > 1e-6 else np.zeros_like(rewards)
            for a, i in zip(grpo_adv, idx, strict=True):
                tokens = list(prompts[q]) + list(res.token_ids[i])
                if len(res.token_ids[i]) == 0:
                    continue
                run.model.eval()
                lt = token_logprobs(teacher, tokens, len(prompts[q]))
                ls = token_logprobs(run.model, tokens, len(prompts[q]))
                gap = lt - ls
                gaps.append(gap.mean().item())
                adv = mx.stop_gradient(kappa * gap + rho * float(a))
                run.model.train()  # gated delta layers only have a backward pass in training mode
                _, g = grad_fn(run.model, tokens, len(prompts[q]), adv)
                grads = accumulate(grads, g)
                n += 1
        run.update(grads, n)
        run.finish_step(
            {
                "kappa": round(kappa, 3),
                "rho": round(rho, 3),
                "reward_mean": float(np.mean(rewards_all)),
                "accuracy": float(np.mean([r >= 1 for r in rewards_all])),
                "teacher_gap": float(np.mean(gaps)) if gaps else None,
                "updated_sequences": n,
                "seconds": round(time.time() - t0, 1),
            }
        )
