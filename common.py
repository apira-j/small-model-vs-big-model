"""Shared code: the prompt, the JSON format, and small file helpers.

Every model (small, fine-tuned, large) gets exactly the same prompt,
so the comparison is fair.
"""
import json
import re
from pathlib import Path

CONTRACTS = ["permanent", "fixed-term", "internship", "apprenticeship", "freelance"]
PERIODS = ["year", "month", "day", "hour"]
FIELDS = ["skills", "salary_min", "salary_max", "salary_period", "contract", "languages"]

SYSTEM_PROMPT = """You extract facts from job ads written in English or French.
Reply with one JSON object and nothing else. Use exactly these keys:
- "skills": list of technical skills, tools and programming languages the candidate is asked for, required or nice to have. Use the usual full name (k8s -> Kubernetes, JS -> JavaScript). Leave out soft skills, and tools the candidate is not asked for.
- "salary_min", "salary_max": numbers in euros, or null. "45-50k" is 45000 and 50000. One single amount goes in both. "Up to X" fills only salary_max. "From X" fills only salary_min. Leave out bonuses, meal vouchers and other benefits.
- "salary_period": "year", "month", "day", "hour", or null if no salary is given.
- "contract": "permanent" (CDI), "fixed-term" (CDD), "internship" (stage), "apprenticeship" (alternance), "freelance", or null.
- "languages": list of human languages the ad asks for, named in English. Do not guess from the language the ad is written in.
Use null or an empty list when the ad does not say."""

# Different ways to write the same skill. Used only when scoring, so that no
# model loses points for writing "Postgres" instead of "PostgreSQL".
ALIASES = {
    "k8s": "kubernetes", "js": "javascript", "ts": "typescript",
    "postgres": "postgresql", "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "amazon web services": "aws", "google cloud": "gcp", "google cloud platform": "gcp",
    "microsoft azure": "azure", "powerbi": "power bi", "microsoft power bi": "power bi",
    "ms excel": "excel", "microsoft excel": "excel", "apache spark": "spark",
    "apache airflow": "airflow", "apache kafka": "kafka", "react.js": "react",
    "reactjs": "react", "node": "node.js", "nodejs": "node.js", "vue": "vue.js",
    "vuejs": "vue.js", "golang": "go", "tf": "tensorflow", "ci/cd pipelines": "ci/cd",
    "hf transformers": "hugging face", "huggingface": "hugging face", "rest apis": "rest api",
    "rest": "rest api", "springboot": "spring boot", "gitlab": "gitlab ci",
    "bus can": "can", "can bus": "can", "langage c": "c", "microsoft sentinel": "sentinel",
    "azure sentinel": "sentinel", "microsoft 365": "office 365", "microsoft office 365": "office 365",
    "sap fi/co": "sap", "ab testing": "a/b testing", "microsoft windows": "windows",
}


def build_messages(ad: str) -> list[dict]:
    """The chat messages sent to every model."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Job ad:\n{ad}"},
    ]


def to_target(label: dict) -> str:
    """The exact text the fine-tuned model learns to write."""
    return json.dumps({f: label[f] for f in FIELDS}, ensure_ascii=False)


def empty_record() -> dict:
    return {"skills": [], "salary_min": None, "salary_max": None,
            "salary_period": None, "contract": None, "languages": []}


def _to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return float(value.replace(" ", "").replace(",", "."))
        except ValueError:
            return None
    return None


def parse_output(text: str) -> tuple[dict, bool]:
    """Turn model output into a clean record.

    Returns (record, valid). If no JSON object can be read, the record is empty
    and valid is False, so a broken answer scores as "found nothing".
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    raw = None
    if start != -1:
        try:
            raw, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            raw = None
    if not isinstance(raw, dict):
        return empty_record(), False

    record = empty_record()
    for field in ("skills", "languages"):
        value = raw.get(field)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list):
            record[field] = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    for field in ("salary_min", "salary_max"):
        record[field] = _to_number(raw.get(field))
    for field, allowed in (("salary_period", PERIODS), ("contract", CONTRACTS)):
        value = raw.get(field)
        if isinstance(value, str) and value.strip().lower() in allowed:
            record[field] = value.strip().lower()
    return record, True


def normalise(name: str) -> str:
    name = " ".join(name.lower().split())
    return ALIASES.get(name, name)


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_test_set() -> list[dict]:
    """Both test sets together. Each row says which one it comes from."""
    return read_jsonl("data/test.jsonl") + read_jsonl("data/hard_test.jsonl")
