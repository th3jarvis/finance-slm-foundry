"""LoRA fine-tune of a Qwen3.5 vision-language model on forgery tiles: the answer is one word, yes or no, and the loss
covers only that answer. LoRA rank 32 on every linear layer, vision tower included.

    python train_tiles.py <model> <tiles dir> <out dir> <epochs> <learning rate> [max steps]"""

import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

from tiles import PROMPT

MODEL, TILES, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
EPOCHS, LR = float(sys.argv[4]), float(sys.argv[5])
MAX_STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else -1

processor = AutoProcessor.from_pretrained(MODEL)
processor.tokenizer.padding_side = "right"
rows = [json.loads(line) for line in (TILES / "tiles.jsonl").open()]
print("tiles", len(rows), "positive", sum(r["label"] for r in rows), flush=True)
PREFIX = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
    tokenize=False,
    add_generation_prompt=True,
)


def collate(batch):
    images = [Image.open(TILES / r["image"]).convert("RGB") for r in batch]
    texts = [PREFIX + ("yes" if r["label"] else "no") + "<|im_end|>\n" for r in batch]
    enc = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = torch.full_like(enc["input_ids"], -100)
    for i in range(len(batch)):
        n = int(enc["attention_mask"][i].sum())
        # The answer word and <|im_end|>: the last tokens before the trailing newline.
        labels[i, n - 3 : n - 1] = enc["input_ids"][i, n - 3 : n - 1]
    enc["labels"] = labels
    return enc


class Rows(torch.utils.data.Dataset):
    def __len__(self):
        return len(rows)

    def __getitem__(self, i):
        return rows[i]


if __name__ == "__main__":
    check = collate(rows[:2])
    for i in range(2):
        kept = check["labels"][i][check["labels"][i] != -100]
        print("answer tokens", repr(processor.tokenizer.decode(kept)), "label", rows[i]["label"], flush=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = get_peft_model(
        model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    )
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=str(OUT / "checkpoints"),
        num_train_epochs=EPOCHS,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=LR,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        save_strategy="steps",
        save_steps=400,
        save_total_limit=6,
        dataloader_num_workers=8,
        remove_unused_columns=False,
        report_to="none",
    )
    Trainer(model=model, args=args, train_dataset=Rows(), data_collator=collate).train()
    model.save_pretrained(OUT / "adapter")
    processor.save_pretrained(OUT / "adapter")
    print("ADAPTER SAVED", flush=True)
