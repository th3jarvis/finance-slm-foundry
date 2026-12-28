"""Runs on one A100: single-turn ATOD with LoRA (a GRPO surrogate whose per-token advantage adds the teacher's
log-probability gap), merge, then scores the tuned model with vLLM on the same dev and test questions as the GRPO run."""
import json
import os
import random
import sys
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from vllm import LLM, SamplingParams

from finqa_scoring import correct, parse, prompt_text

cfg = yaml.safe_load(Path(os.environ.get("ATOD_CONFIG", "config/atod_gpu.yaml")).read_text())
eval_cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
data_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = {s: json.loads((data_dir / f"{s}.json").read_text()) for s in ("train", "dev", "test")}
gold = {r["id"]: r["qa"]["exe_ans"] for s in rows for r in rows[s]}


def messages(row):
    return [{"role": "user", "content": prompt_text(row, eval_cfg["instruction"])}]


def reward(completions, id, **_):
    scores = []
    for c, qid in zip(completions, id):
        text = c[0]["content"] if isinstance(c, list) else c
        has_answer = any(line.lower().startswith("answer:") for line in text.strip().splitlines())
        ok = has_answer and correct(parse(text), gold[qid], eval_cfg["rel_tolerance"])
        scores.append(float(ok) + (cfg["format_reward"] if has_answer else 0.0))
    return scores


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
        f = min(self.state.global_step / cfg["anneal_steps"], 1.0)
        kappa = cfg["kappa_start"] + (cfg["kappa_end"] - cfg["kappa_start"]) * f
        rho = cfg["rho_start"] + (cfg["rho_end"] - cfg["rho_start"]) * f
        cmask = out["completion_mask"].float()
        gap = (teacher - student).clamp(-cfg["gap_clip"], cfg["gap_clip"]) * cmask
        out["advantages"] = kappa * gap + rho * out["advantages"].unsqueeze(1)
        self._metrics["train"]["atod/kappa"].append(kappa)
        self._metrics["train"]["atod/rho"].append(rho)
        self._metrics["train"]["atod/teacher_gap"].append(((gap.sum() / cmask.sum().clamp(min=1)).item()))
        return out


    def _compute_loss(self, model, inputs):
        # TRL trims right padding per micro-batch for the tensors it knows about; trim the per-token advantages to match.
        adv = inputs["advantages"]
        if adv.dim() == 2:
            inputs = {**inputs, "advantages": adv[:, : inputs["completion_ids"].size(1)]}
        return super()._compute_loss(model, inputs)

tok = AutoTokenizer.from_pretrained(cfg["base_model"])
assert len(tok) == len(AutoTokenizer.from_pretrained(cfg["teacher_model"])), "teacher and student must share a tokenizer"
train = rows["train"][:]
random.Random(eval_cfg["seed"]).shuffle(train)
# The same unseen questions as the GRPO run.
train = train[eval_cfg["distill_candidates"] :][: cfg["train_questions"]]
dataset = Dataset.from_list([{"prompt": messages(r), "id": r["id"]} for r in train])
args = GRPOConfig(
    output_dir=str(out / "checkpoints"),
    learning_rate=cfg["learning_rate"],
    max_steps=cfg["max_steps"],
    per_device_train_batch_size=cfg["per_device_train_batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    num_generations=cfg["num_generations"],
    max_completion_length=cfg["max_completion_length"],
    temperature=cfg["temperature"],
    beta=0.0,
    bf16=True,
    gradient_checkpointing=True,
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=cfg["vllm_gpu_memory_utilization"],
    chat_template_kwargs={"enable_thinking": False},
    logging_steps=10,
    save_steps=50,
    report_to="none",
)
peft = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], target_modules="all-linear", task_type="CAUSAL_LM")
trainer = ATODTrainer(model=cfg["base_model"], reward_funcs=reward, args=args, train_dataset=dataset, peft_config=peft)
trainer.train()
trainer.save_model(str(out / "adapter"))
del trainer
torch.cuda.empty_cache()

merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype="bfloat16"), out / "adapter").merge_and_unload()
merged.save_pretrained(out / "merged")
tok.save_pretrained(out / "merged")
del merged

eval_rows = rows["dev"][: cfg["eval_dev_examples"]] + rows["test"][: cfg["eval_test_examples"]]
prompts = [tok.apply_chat_template(messages(r), add_generation_prompt=True, tokenize=False, enable_thinking=False) for r in eval_rows]
llm = LLM(str(out / "merged"), max_model_len=4096, gpu_memory_utilization=0.85)
texts = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=eval_cfg["max_tokens"]))]
oks = [correct(parse(t), r["qa"]["exe_ans"], eval_cfg["rel_tolerance"]) for t, r in zip(texts, eval_rows)]
(out / "eval_atod.jsonl").write_text("".join(json.dumps({"id": r["id"], "ok": o, "output": t}) + "\n" for r, o, t in zip(eval_rows, oks, texts)))
summary = {"atod": {"dev": sum(oks[: cfg["eval_dev_examples"]]), "test": sum(oks[cfg["eval_dev_examples"] :]), "total": sum(oks)}}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
