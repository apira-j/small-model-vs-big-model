"""Publish the dataset, the model and the demo on Hugging Face.

    hf auth login
    python publish.py
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from score import make_table

REPO = "https://github.com/apira-j/small-model-vs-big-model"


def dataset_card():
    return f"""---
license: mit
language: [en, fr]
task_categories: [text-generation]
tags: [synthetic, information-extraction, job-ads]
configs:
- config_name: default
  data_files:
  - {{split: train, path: train.jsonl}}
  - {{split: validation, path: val.jsonl}}
  - {{split: test, path: test.jsonl}}
- config_name: hard_test
  data_files:
  - {{split: test, path: hard_test.jsonl}}
---
# Job ads to JSON (synthetic)

Messy job ads in English and French with their correct answers: skills, salary, contract and languages.
No real ad is included. Companies are invented.

- `train`, `validation`, `test`: written by a script. The test ads use layouts, wordings and skills not found in training.
- `hard_test`: 30 ads written one by one, apart from the script, with AI assistance.

Code: {REPO}
"""


def model_card(base, dataset_id, results):
    return f"""---
license: apache-2.0
base_model: {base}
library_name: peft
language: [en, fr]
datasets: [{dataset_id}]
tags: [lora, information-extraction]
---
# Job ad to JSON (LoRA)

A LoRA adapter for `{base}` that turns job ads into JSON: skills, salary, contract and languages.

{make_table(results)}

**Limits:** trained on synthetic ads only, so expect lower quality on real ones. English and French only, salaries in euros.
Do not use it to make decisions about candidates.

Code and method: {REPO}
"""


SPACE_CARD = """---
title: Job ad to JSON
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
license: mit
---
Demo for """ + REPO + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="adapter")
    p.add_argument("--skip-demo", action="store_true")
    a = p.parse_args()

    results_file = Path("results/results.json")
    if not results_file.exists():
        raise SystemExit("Run score.py first, so the model page shows real results.")
    results = json.loads(results_file.read_text())
    base = json.loads(Path("results/training.json").read_text())["base_model"]

    api = HfApi()
    user = api.whoami()["name"]
    dataset_id, model_id, space_id = f"{user}/job-ads-to-json", f"{user}/job-ad-extractor-lora", f"{user}/job-ad-to-json"

    api.create_repo(dataset_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(repo_id=dataset_id, repo_type="dataset", folder_path="data", allow_patterns="*.jsonl")
    api.upload_file(repo_id=dataset_id, repo_type="dataset", path_in_repo="README.md", path_or_fileobj=dataset_card().encode())
    print(f"Dataset: https://huggingface.co/datasets/{dataset_id}")

    api.create_repo(model_id, exist_ok=True)
    if Path(a.adapter).exists():
        api.upload_folder(repo_id=model_id, folder_path=a.adapter, ignore_patterns="README.md")
    else:
        print("No adapter folder here: keeping the weights already online, updating the page only.")
    api.upload_file(repo_id=model_id, path_in_repo="README.md", path_or_fileobj=model_card(base, dataset_id, results).encode())
    print(f"Model:   https://huggingface.co/{model_id}")

    if a.skip_demo:
        return
    try:  # free accounts can only create Gradio Spaces on ZeroGPU
        api.create_repo(space_id, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    except HfHubHTTPError as e:
        raise SystemExit(f"The dataset and model are online, but the demo was refused: {e}\n"
                         "Create a Gradio Space called job-ad-to-json by hand on huggingface.co/new-space "
                         "with ZeroGPU hardware, then run this again.")
    api.add_space_variable(space_id, "ADAPTER", model_id)
    api.add_space_variable(space_id, "BASE_MODEL", base)
    for name in ("app.py", "common.py", "predict.py"):
        api.upload_file(repo_id=space_id, repo_type="space", path_in_repo=name, path_or_fileobj=name)
    api.upload_file(repo_id=space_id, repo_type="space", path_in_repo="requirements.txt",
                    path_or_fileobj=b"torch\ntransformers>=5\npeft>=0.18\naccelerate\n")
    api.upload_file(repo_id=space_id, repo_type="space", path_in_repo="README.md", path_or_fileobj=SPACE_CARD.encode())
    print(f"Demo:    https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
