import argparse
import importlib.metadata as md
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/hf")

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, Trainer, TrainingArguments,
                          set_seed)

from prompts import answer_json, build_messages

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--alpha", type=int, default=32)
p.add_argument("--dropout", type=float, default=0.05)
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--accumulate", type=int, default=4)
p.add_argument("--max-length", type=int, default=1536)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--check-only", action="store_true")
args = p.parse_args()

out_dir = ROOT / "outputs" / args.name
if out_dir.exists():
    raise SystemExit(f"{out_dir} exists. Choose another --name.")
set_seed(args.seed)


def load(name):
    with (ROOT / f"data/splits/{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.eos_token != "<|im_end|>":
    raise SystemExit(f"Unexpected end token: {tokenizer.eos_token}")


def encode(ex):
    """Prompt exactly as in predict.py, then the answer. Only the answer is learned."""
    prompt = tokenizer.apply_chat_template(
        build_messages(ex), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_json(ex) + tokenizer.eos_token,
                           add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}


def prepare(name, limit):
    encoded = [encode(e) for e in load(name)]
    lengths = sorted(len(e["input_ids"]) for e in encoded)
    kept = [e for e in encoded if len(e["input_ids"]) <= args.max_length]
    print(f"{name}: {len(encoded):,} rows | tokens: median "
          f"{lengths[len(lengths) // 2]}, 99th percentile "
          f"{lengths[int(len(lengths) * 0.99)]}, longest {lengths[-1]} | "
          f"dropped as too long: {len(encoded) - len(kept)}")
    return kept[:limit]


train_ids = {e["id"] for e in load("train")}
if train_ids & {e["id"] for e in load("val")}:
    raise SystemExit("LEAK: training and validation share products.")
train_data = prepare("train", args.limit)
val_data = prepare("val", args.limit)

print("\n=== WHAT THE MODEL READS (not graded) ===")
first = train_data[0]
print(tokenizer.decode([t for t, l in zip(first["input_ids"], first["labels"])
                        if l == -100]))
print("=== WHAT THE MODEL LEARNS (must be only the JSON and the end token) ===")
for e in train_data[:5]:
    print(tokenizer.decode([l for l in e["labels"] if l != -100]))
if args.check_only:
    raise SystemExit("\nCheck finished. Nothing was trained.")


def collate(batch):
    longest = max(len(e["input_ids"]) for e in batch)

    def pad(values, filler):
        return values + [filler] * (longest - len(values))

    return {
        "input_ids": torch.tensor(
            [pad(e["input_ids"], tokenizer.pad_token_id) for e in batch]),
        "attention_mask": torch.tensor(
            [pad([1] * len(e["input_ids"]), 0) for e in batch]),
        "labels": torch.tensor([pad(e["labels"], -100) for e in batch]),
    }


from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    dtype=torch.bfloat16, device_map={"": 0})
model.config.use_cache = False
model = prepare_model_for_kbit_training(
    model, use_gradient_checkpointing=True,
    activation_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(
    r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
    target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulate,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        eval_on_start=True,
        save_strategy="epoch",
        prediction_loss_only=True,
        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed),
    data_collator=collate,
    train_dataset=train_data,
    eval_dataset=val_data,
    processing_class=tokenizer)

start = time.time()
trainer.train()
settings = {
    "model": MODEL,
    "model_version": getattr(model.config, "_commit_hash", None),
    "arguments": vars(args), "train_rows": len(train_data),
    "minutes": round((time.time() - start) / 60, 1),
    "packages": {k: md.version(k) for k in
                 ["torch", "transformers", "peft", "bitsandbytes", "accelerate"]},
    "log": trainer.state.log_history}
(out_dir / "training_settings.json").write_text(
    json.dumps(settings, indent=2), encoding="utf-8")

print("\n=== VALIDATION LOSS ===")
for row in trainer.state.log_history:
    if "eval_loss" in row:
        print(f"epoch {row['epoch']:.0f}: {row['eval_loss']:.4f}")
print(f"Minutes: {settings['minutes']}")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
print("Checkpoints:", *sorted(c.name for c in out_dir.glob("checkpoint-*")))