"""Web demo: paste a job ad, get JSON. Runs on Hugging Face Spaces (ZeroGPU) or locally."""
import json
import os

try:
    import spaces  # exists only on Hugging Face Spaces; must be imported before torch
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

import gradio as gr

from common import parse_output
from predict import generate, load

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
tokenizer, model = load(BASE, os.environ.get("ADAPTER", "adapter"))

EXAMPLES = [
    "STAGE 6 mois - Data (H/F) | Lyon | 1 300 €/mois + tickets resto | Python, SQL, un peu de Docker | anglais courant",
    "Backend dev wanted!! Go + Postgres, k8s is a plus. 55-65k, permanent, Paris. We don't use Java anymore.",
]


@gpu
def extract(ad):
    if not ad.strip():
        return "Paste a job ad first."
    record, valid = parse_output(generate(tokenizer, model, [ad[:6000]])[0])
    return json.dumps(record, indent=2, ensure_ascii=False) if valid else "The model did not return valid JSON for this ad."


demo = gr.Interface(
    fn=extract,
    inputs=gr.Textbox(lines=10, label="Job ad (English or French)"),
    outputs=gr.Code(language="json", label="Extracted facts"),
    examples=EXAMPLES,
    cache_examples=False,
    title="Job ad to JSON",
    description="A small open model, fine-tuned with LoRA, that pulls skills, salary, contract and languages out of messy job ads. It can make mistakes.",
)

if __name__ == "__main__":
    demo.launch()
