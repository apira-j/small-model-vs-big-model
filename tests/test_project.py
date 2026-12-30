"""Quick checks that need no GPU and no internet: pytest"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from common import ALIASES, CONTRACTS, FIELDS, PERIODS, empty_record, normalise, parse_output, read_jsonl, to_target
from make_data import TEST_ONLY_SKILLS, make_split
from score import cost_per_1000, f1, facts

HARD = read_jsonl(ROOT / "data/hard_test.jsonl")


def test_parse_good_messy_and_broken_answers():
    label = {**empty_record(), "skills": ["Python"], "contract": "permanent"}
    assert parse_output(to_target(label)) == (label, True)
    assert parse_output("Sure!\n```json\n" + to_target(label) + "\n```") == (label, True)
    assert parse_output('{"skills": ["Pyth') == (empty_record(), False)
    assert parse_output("[1, 2]") == (empty_record(), False)
    assert parse_output('{"salary_min": "45000", "contract": "Permanent"}')[0]["salary_min"] == 45000


def test_f1():
    truth = facts({**empty_record(), "skills": ["Python", "SQL"]})
    pred = facts({**empty_record(), "skills": ["python", "Java"]})
    assert f1([(truth, truth)]) == 1
    assert f1([(truth, pred)]) == pytest.approx(0.5)
    assert f1([(truth, set())]) == 0


def test_cost():
    prices = {"gpu_per_hour": 3.6, "api_input_per_million": 1, "api_output_per_million": 2}
    assert cost_per_1000([{"kind": "local", "seconds": 1}], prices) == pytest.approx(1)
    assert cost_per_1000([{"kind": "api", "tokens_in": 500, "tokens_out": 100}], prices) == pytest.approx(0.7)


def test_other_spellings_count_as_the_same_skill():
    assert normalise("Postgres") == normalise("PostgreSQL")
    assert normalise("K8s") == "kubernetes"


@pytest.mark.parametrize("rows", [make_split(300, "train", 1, "a"), make_split(300, "test", 2, "b"), HARD],
                         ids=["train", "test", "handwritten"])
def test_labels_match_the_ads(rows):
    for row in rows:
        label, ad = row["label"], row["ad"].lower()
        assert list(label) == FIELDS
        assert label["contract"] in CONTRACTS + [None]
        assert label["salary_period"] in PERIODS + [None]
        assert (label["salary_period"] is None) == (label["salary_min"] is None and label["salary_max"] is None)
        for skill in label["skills"]:
            spellings = [k for k, v in ALIASES.items() if v == normalise(skill)] + [skill.lower()]
            assert any(s in ad for s in spellings), (row["id"], skill)
        digits = "".join(c for c in ad.replace(",", ".") if c not in "  \u202f")
        for n in (label["salary_min"], label["salary_max"]):
            if n is not None:
                forms = {f"{n:g}", f"{n:.2f}", str(n), f"{n / 1000:g}"}
                if n >= 1000:
                    forms.add(f"{int(n) // 1000}.{int(n) % 1000:03d}")
                assert any(f in digits for f in forms), (row["id"], n)


def test_test_ads_are_really_new():
    train, test = make_split(300, "train", 1, "a"), make_split(100, "test", 2, "b")
    used = {s for r in train for s in r["label"]["skills"]}
    assert not used & set(TEST_ONLY_SKILLS)
    assert not {r["ad"] for r in train} & {r["ad"] for r in test}
