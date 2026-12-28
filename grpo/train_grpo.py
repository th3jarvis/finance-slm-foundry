"""Runs on one A100: GRPO with LoRA, merge, then scores base and tuned with vLLM on the same dev and test questions."""
import json
import random
import sys
from pathlib import Path

import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from vllm import LLM, SamplingParams

from finqa_scoring import correct, parse, prompt_text

cfg = yaml.safe_load(Path("config/grpo.yaml").read_text())
eval_cfg = yaml.safe_load(Path("config/finqa.yaml").read_text())
data_dir, model_path, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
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


train = rows["train"][:]
random.Random(eval_cfg["seed"]).shuffle(train)
# Questions after the ones used for distillation, so GRPO sees material the model has not been trained on.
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
    beta=cfg["beta"],
    bf16=True,
    gradient_checkpointing=True,
    use_vllm=True,
    vllm_mode="colocate",
    chat_template_kwargs={"enable_thinking": False},
    logging_steps=10,
    save_steps=100,
    report_to="none",
)
peft = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], target_modules="all-linear", task_type="CAUSAL_LM")
trainer = GRPOTrainer(model=model_path, reward_funcs=reward, args=args, train_dataset=dataset, peft_config=peft)
trainer.train()
trainer.save_model(str(out / "adapter"))
del trainer

tok = AutoTokenizer.from_pretrained(model_path)
merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_path, dtype="bfloat16"), out / "adapter").merge_and_unload()
merged.save_pretrained(out / "merged")
tok.save_pretrained(out / "merged")
del merged

eval_rows = rows["dev"][: cfg["eval_dev_examples"]] + rows["test"][: cfg["eval_test_examples"]]
prompts = [tok.apply_chat_template(messages(r), add_generation_prompt=True, tokenize=False, enable_thinking=False) for r in eval_rows]
greedy = SamplingParams(temperature=0, max_tokens=eval_cfg["max_tokens"])
summary = {}
for label, path in (("base", model_path), ("grpo", str(out / "merged"))):
    llm = LLM(path, max_model_len=4096, gpu_memory_utilization=0.85)
    texts = [o.outputs[0].text for o in llm.generate(prompts, greedy)]
    oks = [correct(parse(t), r["qa"]["exe_ans"], eval_cfg["rel_tolerance"]) for t, r in zip(texts, eval_rows)]
    (out / f"eval_{label}.jsonl").write_text("".join(json.dumps({"id": r["id"], "ok": o, "output": t}) + "\n" for r, o, t in zip(eval_rows, oks, texts)))
    summary[label] = {"dev": sum(oks[: cfg["eval_dev_examples"]]), "test": sum(oks[cfg["eval_dev_examples"] :]), "total": sum(oks)}
    del llm
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
