"""GRPO and single-turn ATOD on one NVIDIA GPU with TRL, vLLM (colocated) and PEFT LoRA. After training, the adapter
is merged and the tuned model is scored with vLLM on the same dev and test questions as every other run.

grpo  GRPO on the FinQA correctness reward; also scores the base model for comparison.
atod  a GRPO surrogate whose per-token advantage adds the teacher's clipped log-probability gap, weighted by kappa,
      to the group advantage, weighted by rho (arXiv 2606.27814). kappa and rho anneal linearly over anneal_steps."""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from finslm.finqa import eval_vllm
from finslm.finqa.data import load_split, unseen_train
from finslm.finqa.prompts import messages
from finslm.finqa.scoring import reward
from finslm.merge import merge_peft_adapter
from finslm.schedule import kappa_rho


def reward_fn(cfg: dict):
    gold = {r["id"]: r["qa"]["exe_ans"] for s in ("train", "dev", "test") for r in load_split(cfg, s)}

    def score(completions, id, **_):
        scores = []
        for c, qid in zip(completions, id, strict=True):
            text = c[0]["content"] if isinstance(c, list) else c
            scores.append(reward(text, gold[qid], cfg["rel_tolerance"], cfg["format_reward"]))
        return scores

    return score


def dataset(cfg: dict) -> Dataset:
    train = unseen_train(cfg)[: cfg["train_questions"]]
    return Dataset.from_list([{"prompt": messages(r, cfg["instruction"]), "id": r["id"]} for r in train])


@torch.no_grad()
def token_logps(model, ids, mask, keep, chunk=2):
    """Log-probability of each of the last `keep` tokens. Only the completion positions get logits (FinQA prompts are
    long), and small batches bound the memory."""
    parts = []
    for i in range(0, ids.size(0), chunk):
        out = model(input_ids=ids[i : i + chunk], attention_mask=mask[i : i + chunk], logits_to_keep=keep + 1)
        logits = out.logits[:, :-1].float()
        parts.append(logits.log_softmax(-1).gather(-1, ids[i : i + chunk, -keep:, None]).squeeze(-1))
    return torch.cat(parts)


def atod_trainer(cfg: dict):
    class ATODTrainer(GRPOTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.teacher = AutoModelForCausalLM.from_pretrained(cfg["teacher_model"], dtype=torch.bfloat16)
            self.teacher.to(self.accelerator.device).eval().requires_grad_(False)

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            ids = torch.cat([out["prompt_ids"], out["completion_ids"]], dim=1)
            mask = torch.cat([out["prompt_mask"], out["completion_mask"]], dim=1)
            keep = out["completion_ids"].size(1)
            teacher = token_logps(self.teacher, ids, mask, keep)
            student = token_logps(self.model, ids, mask, keep)
            kappa, rho = kappa_rho(cfg, self.state.global_step)
            cmask = out["completion_mask"].float()
            gap = (teacher - student).clamp(-cfg["gap_clip"], cfg["gap_clip"]) * cmask
            out["advantages"] = kappa * gap + rho * out["advantages"].unsqueeze(1)
            self._metrics["train"]["atod/kappa"].append(kappa)
            self._metrics["train"]["atod/rho"].append(rho)
            self._metrics["train"]["atod/teacher_gap"].append((gap.sum() / cmask.sum().clamp(min=1)).item())
            return out

        def _compute_loss(self, model, inputs):
            # TRL trims right padding per micro-batch for the tensors it knows about; trim the per-token advantages.
            adv = inputs["advantages"]
            if adv.dim() == 2:
                inputs = {**inputs, "advantages": adv[:, : inputs["completion_ids"].size(1)]}
            return super()._compute_loss(model, inputs)

    return ATODTrainer


def merge(cfg: dict, tok, out: Path) -> Path:
    # PeftModel.merge_and_unload silently merged nothing for Qwen3.5 (the adapter keys did not match the loaded model),
    # so the weights are folded in directly and every adapter module must match a base weight.
    merge_peft_adapter(out / "adapter", out / "merged")
    tok.save_pretrained(out / "merged")
    return out / "merged"


def run(cfg: dict, method: str, output_dir: str | None) -> None:
    out = Path(output_dir or cfg["run_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if method == "atod":
        teacher_tok = AutoTokenizer.from_pretrained(cfg["teacher_model"])
        assert len(tok) == len(teacher_tok), "teacher and student must share a tokenizer"
    trainer_cls = atod_trainer(cfg) if method == "atod" else GRPOTrainer
    args = GRPOConfig(output_dir=str(out / "checkpoints"), **cfg["grpo_args"])
    trainer = trainer_cls(
        model=cfg["model"],
        reward_funcs=reward_fn(cfg),
        args=args,
        train_dataset=dataset(cfg),
        peft_config=LoraConfig(**cfg["lora"]),
    )
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    del trainer
    torch.cuda.empty_cache()
    merged = merge(cfg, tok, out)

    models = ([("base", cfg["model"])] if cfg["eval_base"] else []) + [(method, str(merged))]
    summary = {label: eval_vllm.score(cfg, path, label, out) for label, path in models}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
