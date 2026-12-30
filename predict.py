"""Run the small model on the test ads, before or after fine-tuning.

    python predict.py --name untuned
    python predict.py --name fine-tuned --adapter adapter
"""
import argparse
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import build_messages, load_test_set, parse_output, write_jsonl


def load(model_name, adapter=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16 if device == "cuda" else torch.float32)
    # Merge LoRA into the weights: same answers, full speed. Done on the CPU because
    # Hugging Face's free demo hardware has no GPU while the app is starting.
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, torch_device="cpu").merge_and_unload()
    return tokenizer, model.to(device).eval()


@torch.no_grad()
def generate(tokenizer, model, ads, max_new_tokens=256):
    prompts = [tokenizer.apply_chat_template(build_messages(ad), tokenize=False, add_generation_prompt=True) for ad in ads]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                         max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="name shown in the results table")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter")
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()

    tokenizer, model = load(a.model, a.adapter)
    rows = load_test_set()
    generate(tokenizer, model, [rows[0]["ad"]], 8)  # warm-up, not timed

    out = []
    for i in range(0, len(rows), a.batch_size):
        batch = rows[i:i + a.batch_size]
        start = time.perf_counter()
        texts = generate(tokenizer, model, [r["ad"] for r in batch])
        seconds = (time.perf_counter() - start) / len(batch)
        for row, text in zip(batch, texts):
            record, valid = parse_output(text)
            out.append({"id": row["id"], "prediction": record, "valid_json": valid, "seconds": seconds,
                        "kind": "local", "model": a.model, "raw": text})
        print(f"{len(out)}/{len(rows)}")
    write_jsonl(f"results/predictions/{a.name}.jsonl", out)


if __name__ == "__main__":
    main()
