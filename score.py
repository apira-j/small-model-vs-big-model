"""Compare all models with the correct answers and write the results.

    python score.py

Writes results/results.json, results/errors.md, and the table in README.md.
"""
import json
import random
from pathlib import Path

from common import FIELDS, load_test_set, normalise, read_jsonl

ORDER = ["untuned", "fine-tuned", "large"]


def facts(record):
    """A record as a set of facts, e.g. ('skills', 'python'), ('contract', 'permanent')."""
    out = {("skills", normalise(s)) for s in record["skills"]}
    out |= {("languages", normalise(s)) for s in record["languages"]}
    for field in ("salary_min", "salary_max"):
        if record[field] is not None:
            out.add((field, round(float(record[field]), 2)))
    out |= {(field, record[field]) for field in ("salary_period", "contract") if record[field]}
    return out


def f1(pairs, field=None):
    """Micro F1 over (truth, prediction) fact sets: right facts found, minus invented and missed ones."""
    right = wrong = missed = 0
    for truth, pred in pairs:
        if field:
            truth, pred = ({x for x in s if x[0] == field} for s in (truth, pred))
        right += len(truth & pred)
        wrong += len(pred - truth)
        missed += len(truth - pred)
    total = 2 * right + wrong + missed
    return 2 * right / total if total else 1.0


def f1_range(pairs, rounds=1000):
    """95% range for F1, found by resampling the ads (bootstrap)."""
    rng = random.Random(0)
    scores = sorted(f1(rng.choices(pairs, k=len(pairs))) for _ in range(rounds))
    return scores[int(0.025 * rounds)], scores[int(0.975 * rounds) - 1]


def same(truth, pred, fields):
    return {x for x in truth if x[0] in fields} == {x for x in pred if x[0] in fields}


def cost_per_1000(rows, prices):
    if rows[0]["kind"] == "local":  # rent of a GPU that is always busy
        return sum(r["seconds"] for r in rows) / len(rows) * 1000 / 3600 * prices["gpu_per_hour"]
    dollars = sum(r["tokens_in"] * prices["api_input_per_million"] + r["tokens_out"] * prices["api_output_per_million"]
                  for r in rows) / 1e6
    return dollars / len(rows) * 1000


def score_model(rows, truth, prices):
    pairs = [(facts(truth[r["id"]]["label"]), facts(r["prediction"])) for r in rows]
    n = len(rows)
    result = {"model": rows[0]["model"], "ads": n, "f1": f1(pairs), "f1_range": f1_range(pairs)}
    for source in ("synthetic", "handwritten"):
        part = [p for p, r in zip(pairs, rows) if truth[r["id"]]["source"] == source]
        result[f"f1_{source}"] = f1(part) if part else None
    salary = ("salary_min", "salary_max", "salary_period")
    result |= {
        "skills_f1": f1(pairs, "skills"),
        "languages_f1": f1(pairs, "languages"),
        "salary_accuracy": sum(same(t, p, salary) for t, p in pairs) / n,
        "contract_accuracy": sum(same(t, p, ("contract",)) for t, p in pairs) / n,
        "all_fields_right": sum(same(t, p, FIELDS) for t, p in pairs) / n,
        "valid_json": sum(r["valid_json"] for r in rows) / n,
        "seconds_per_ad": sum(r["seconds"] for r in rows) / n,
        "cost_per_1000": cost_per_1000(rows, prices),
    }
    return result


def make_table(results):
    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}%"
    lines = [("Model", lambda r: f"`{r['model']}`"),
             ("**F1, all facts**", lambda r: f"**{pct(r['f1'])}**"),
             ("95% range", lambda r: f"{pct(r['f1_range'][0])} to {pct(r['f1_range'][1])}"),
             ("F1, hand-written ads", lambda r: pct(r["f1_handwritten"])),
             ("F1, synthetic ads", lambda r: pct(r["f1_synthetic"])),
             ("Skills F1", lambda r: pct(r["skills_f1"])),
             ("Languages F1", lambda r: pct(r["languages_f1"])),
             ("Salary fully right", lambda r: pct(r["salary_accuracy"])),
             ("Contract right", lambda r: pct(r["contract_accuracy"])),
             ("Whole ad right", lambda r: pct(r["all_fields_right"])),
             ("Valid JSON", lambda r: pct(r["valid_json"])),
             ("Seconds per ad", lambda r: f"{r['seconds_per_ad']:.2f}"),
             ("Cost per 1,000 ads", lambda r: f"${r['cost_per_1000']:.3f}")]
    names = list(results)
    out = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    out += [f"| {label} | " + " | ".join(show(results[n]) for n in names) + " |" for label, show in lines]
    return "\n".join(out)


def write_errors(rows, truth, path):
    """The fine-tuned model's mistakes, to read and learn from."""
    out = ["# Mistakes of the fine-tuned model\n"]
    for r in rows:
        t, p = facts(truth[r["id"]]["label"]), facts(r["prediction"])
        if t != p:
            show = lambda s: ", ".join(f"{a}={b}" for a, b in sorted(s, key=str)) or "none"
            out.append(f"## {r['id']}\n\n```\n{truth[r['id']]['ad']}\n```\n\n- Missed: {show(t - p)}\n- Invented: {show(p - t)}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def update_readme(text, path="README.md"):
    start, end = "<!-- RESULTS -->", "<!-- /RESULTS -->"
    readme = Path(path).read_text(encoding="utf-8")
    before, rest = readme.split(start, 1)
    after = rest.split(end, 1)[1]
    Path(path).write_text(f"{before}{start}\n{text}\n{end}{after}", encoding="utf-8")


def cv_line(results):
    small, large = results["fine-tuned"], results["large"]
    ratio = large["cost_per_1000"] / small["cost_per_1000"]
    cost = f"at {ratio:.1f}x lower cost" if ratio > 1 else f"(cost was NOT lower: {1 / ratio:.1f}x higher)"
    return (f"Fine-tuned {small['model'].split('/')[-1]} for structured extraction, reaching {100 * small['f1']:.0f}% F1 "
            f"against {100 * large['f1']:.0f}% for {large['model'].split('/')[-1]}, {cost}.")


def main():
    prices = json.loads(Path("prices.json").read_text())
    truth = {r["id"]: r for r in load_test_set()}
    predictions = {p.stem: read_jsonl(p) for p in Path("results/predictions").glob("*.jsonl")}
    predictions = {k: v for k, v in predictions.items() if v}
    if not predictions:
        raise SystemExit("No predictions yet. Run predict.py and predict_api.py first.")

    # Only compare models that answered every test ad. A few ads prove nothing.
    names = []
    for name in sorted(predictions, key=lambda n: (ORDER.index(n) if n in ORDER else 99, n)):
        done = {r["id"] for r in predictions[name]}
        if done == set(truth):
            names.append(name)
        else:
            print(f"NOT FINISHED: {name} answered {len(done & set(truth))} of {len(truth)} ads, so it is left out.")
    if not names:
        raise SystemExit("No model has answered every test ad yet.")
    kept = {n: predictions[n] for n in names}
    results = {n: score_model(kept[n], truth, prices) for n in names}

    Path("results/results.json").write_text(json.dumps(results, indent=2))
    table = make_table(results)
    pending = "" if "large" in results else " The large model's run is not finished yet."
    update_readme(f"\nMeasured on {len(truth)} test ads. Prices checked {prices['checked']}.{pending}\n\n{table}\n")
    if "fine-tuned" in kept:
        write_errors(kept["fine-tuned"], truth, "results/errors.md")
    print(table)
    if "fine-tuned" in results and "large" in results:
        print("\nCV line:\n" + cv_line(results))


if __name__ == "__main__":
    main()
