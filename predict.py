import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/hf")

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, GenerationConfig)

from prompts import answer_json, build_messages
from scoring import print_report, score

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 160

p = argparse.ArgumentParser()
p.add_argument("--name", required=True, help="name for the result files")
p.add_argument("--split", default="val", choices=["val", "test"])
p.add_argument("--shots", type=int, default=0)
p.add_argument("--adapter", default=None)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--final", action="store_true", help="required for the test set")
args = p.parse_args()

if args.split == "test" and not args.final:
    raise SystemExit("The test set is for one final score. Add --final if sure.")
out_dir = ROOT / "results"
out_dir.mkdir(exist_ok=True)
pred_path = out_dir / f"{args.name}_{args.split}_predictions.jsonl"
score_path = out_dir / f"{args.name}_{args.split}_scores.json"
if pred_path.exists():
    raise SystemExit(f"{pred_path} exists. Choose another --name.")


def load(name):
    with (ROOT / f"data/splits/{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def choose_shots(n):
    """Short training examples that cover found and null for many fields."""
    pool = [e for e in load("train")
            if len(e["text"]) <= 300 and len(e["answer"]) >= 3]
    random.Random(42).shuffle(pool)
    chosen, covered = [], set()
    for _ in range(n):
        best = max(pool, key=lambda e: len(
            {(k, v is None) for k, v in e["answer"].items()} - covered))
        pool.remove(best)
        chosen.append(best)
        covered |= {(k, v is None) for k, v in best["answer"].items()}
    return chosen


examples = load(args.split)[: args.limit]
shots = choose_shots(args.shots)
for s in shots:
    print("SHOT:", s["text"][:120], "->", answer_json(s))

tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    dtype=torch.bfloat16, device_map={"": 0})
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

generation = GenerationConfig(
    do_sample=False, repetition_penalty=1.0, max_new_tokens=MAX_NEW_TOKENS,
    eos_token_id=model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id)
model.generation_config = generation
eos = generation.eos_token_id
eos = set(eos if isinstance(eos, list) else [eos])

prompts = [tokenizer.apply_chat_template(
    build_messages(e, shots), tokenize=False, add_generation_prompt=True)
    for e in examples]
lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in prompts]
print(f"Prompt tokens: longest {max(lengths):,}, "
      f"average {sum(lengths) / len(lengths):.0f}. Nothing is cut off.")

order = sorted(range(len(prompts)), key=lambda i: lengths[i], reverse=True)
outputs, unfinished = [None] * len(prompts), 0
start = time.time()
for b in range(0, len(order), args.batch_size):
    ids = order[b: b + args.batch_size]
    batch = tokenizer([prompts[i] for i in ids], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        result = model.generate(**batch, generation_config=generation)
    new_tokens = result[:, batch["input_ids"].shape[1]:]
    for i, tokens in zip(ids, new_tokens):
        unfinished += not (eos & set(tokens.tolist()))
        outputs[i] = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    print(f"{min(b + args.batch_size, len(order))}/{len(order)}", flush=True)

with pred_path.open("w", encoding="utf-8") as f:
    for e, o in zip(examples, outputs):
        f.write(json.dumps({"id": e["id"], "expected": e["answer"], "output": o},
                           ensure_ascii=False) + "\n")
scores = score(examples, outputs)
scores["settings"] = vars(args)
score_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")

print("\n=== FIVE REPLIES ===")
for e, o in list(zip(examples, outputs))[:5]:
    print(f"\n{e['text'][:150]}\n  expected: {answer_json(e)}\n  model:    {o[:300]}")
print_report(args.name, scores)
print(f"\nReplies cut off at {MAX_NEW_TOKENS} tokens: {unfinished}")
print(f"Seconds spent generating: {time.time() - start:.0f}")
print(f"Saved {pred_path} and {score_path}")