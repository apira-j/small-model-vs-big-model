"""Run a large model on the same test ads through an API (Groq by default).

Any service with an OpenAI-style API works: change --base-url and --model.
Answers are saved one by one. If you hit the free limit, run it again later
and it continues where it stopped.

    export GROQ_API_KEY=...
    python predict_api.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

from common import build_messages, load_test_set, parse_output, read_jsonl


def ask(client, model, ad, effort):
    """One request, waiting and retrying when the per-minute limit is reached.
    Waiting time is not counted in the speed."""
    extra = {"reasoning_effort": effort} if effort else {}
    for _ in range(8):
        start = time.perf_counter()
        try:
            r = client.chat.completions.create(model=model, messages=build_messages(ad),
                                               temperature=0, max_tokens=1500, **extra)
            return r, time.perf_counter() - start
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after") or 20)
            if wait > 120:
                sys.exit(f"Free limit reached. Progress is saved. Run the same command again in {wait / 60:.0f} minutes.")
            print(f"  limit reached, waiting {wait:.0f}s")
            time.sleep(wait + 1)
        except (APIConnectionError, InternalServerError):
            time.sleep(5)
    sys.exit("The API kept refusing. Progress is saved, try again later.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="large")
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    p.add_argument("--key-env", default="GROQ_API_KEY", help="environment variable that holds the key")
    p.add_argument("--effort", default="low", help="reasoning effort; use '' for models without it")
    p.add_argument("--pause", type=float, default=6, help="seconds between requests")
    a = p.parse_args()

    key = os.environ.get(a.key_env)
    if not key:
        sys.exit(f"Set {a.key_env} first.")
    client = OpenAI(api_key=key, base_url=a.base_url, max_retries=0, timeout=60)

    path = Path(f"results/predictions/{a.name}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_jsonl(path)
    if any(d["model"] != a.model for d in done):
        sys.exit(f"{path} holds answers from another model. Delete it or use another --name.")
    done_ids = {d["id"] for d in done}
    todo = [r for r in load_test_set() if r["id"] not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} to go")

    with path.open("a", encoding="utf-8") as f:
        for n, row in enumerate(todo, 1):
            r, seconds = ask(client, a.model, row["ad"], a.effort)
            text = r.choices[0].message.content or ""
            record, valid = parse_output(text)
            f.write(json.dumps({"id": row["id"], "prediction": record, "valid_json": valid, "seconds": seconds,
                                "kind": "api", "model": a.model, "tokens_in": r.usage.prompt_tokens,
                                "tokens_out": r.usage.completion_tokens, "raw": text}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(todo)}")
            time.sleep(a.pause)


if __name__ == "__main__":
    main()
