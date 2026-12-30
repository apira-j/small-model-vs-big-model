"""Fine-tune a small open model with LoRA, using a plain PyTorch training loop.

LoRA freezes the original model and trains only small extra matrices, which is
why this fits on a free Colab GPU.

    python train.py
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from common import build_messages, read_jsonl, to_target


def encode(tokenizer, row, max_len):
    """Prompt + answer as token ids. Prompt tokens get label -100, which PyTorch
    ignores, so the model is graded only on the JSON it writes."""
    prompt = tokenizer.apply_chat_template(build_messages(row["ad"]), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(to_target(row["label"]) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    if len(ids) > max_len:
        return None
    return ids, [-100] * len(prompt_ids) + answer_ids


def make_batch(items, pad_id, device):
    longest = max(len(ids) for ids, _ in items)
    def pad(seqs, value):
        return torch.tensor([s + [value] * (longest - len(s)) for s in seqs], device=device)
    return {"input_ids": pad([i for i, _ in items], pad_id),
            "attention_mask": pad([[1] * len(i) for i, _ in items], 0),
            "labels": pad([l for _, l in items], -100)}


@torch.no_grad()
def validation_loss(model, data, batch_size, pad_id, device, use_amp):
    model.eval()
    losses = []
    for i in range(0, len(data), batch_size):
        with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
            losses.append(model(**make_batch(data[i:i + batch_size], pad_id, device)).loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="adapter")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=4, help="batches per weight update")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16, help="size of the LoRA matrices")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--limit", type=int, help="use only the first N training ads (quick test)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if device == "cpu":
        print("WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU")

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if use_amp else torch.float32).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    rows = read_jsonl("data/train.jsonl")[:a.limit]
    train = [e for e in (encode(tokenizer, r, a.max_len) for r in rows) if e]
    val = [e for e in (encode(tokenizer, r, a.max_len) for r in read_jsonl("data/val.jsonl")) if e]
    print(f"{len(train)} training ads, {len(val)} validation ads, {len(rows) - len(train)} too long and skipped")

    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    batches_per_epoch = math.ceil(len(train) / a.batch_size)
    total_updates = math.ceil(batches_per_epoch / a.accumulate) * a.epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, total_updates // 20), total_updates)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    pad_id = tokenizer.pad_token_id

    model.train()
    history, best, update, started = [], float("inf"), 0, time.time()
    for epoch in range(1, a.epochs + 1):
        random.shuffle(train)
        running = []
        for b in range(batches_per_epoch):
            batch = make_batch(train[b * a.batch_size:(b + 1) * a.batch_size], pad_id, device)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss / a.accumulate).backward()
            running.append(loss.item())
            if (b + 1) % a.accumulate == 0 or b + 1 == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad()
                update += 1
                if update % 10 == 0:
                    print(f"epoch {epoch}  update {update}/{total_updates}  loss {sum(running[-40:]) / len(running[-40:]):.4f}")
        val_loss = validation_loss(model, val, a.batch_size, pad_id, device, use_amp)
        history.append({"epoch": epoch, "train_loss": sum(running) / len(running), "val_loss": val_loss})
        print(f"epoch {epoch} done, validation loss {val_loss:.4f}")
        if val_loss < best:  # keep only the best version
            best = val_loss
            model.save_pretrained(a.out)
            tokenizer.save_pretrained(a.out)

    info = {"base_model": a.model, "settings": vars(a), "history": history, "minutes": round((time.time() - started) / 60, 1)}
    Path("results").mkdir(exist_ok=True)
    Path("results/training.json").write_text(json.dumps(info, indent=2))
    print(f"Saved to {a.out}/ after {info['minutes']} minutes")


if __name__ == "__main__":
    main()
