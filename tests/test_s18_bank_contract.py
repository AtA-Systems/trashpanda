"""Black-box checks for the in-memory S18 bank; no generated artifacts needed."""

import re
import unicodedata
from collections import Counter
from copy import deepcopy

import pytest

from scripts.s18_bank import build

pytestmark = pytest.mark.acceptance


LANGS = ("en", "es")
FAMILIES = ("polarity", "roles", "pos", "sense", "combined")
COUNTS = {
    "sanity": {"bag": 4, "broad": 4},
    "dev": {"bag": 32, "broad": 32, "stable": 64},
    "confirm": {"bag": 64, "broad": 64, "stable": 128},
}
MARKER = re.compile(r"[{}]|<[^>]*>|\[[^\]]*\]|__\w+__|\b(?:TODO|FIXME|TBD)\b|\ufffd")


@pytest.fixture(scope="module")
def bank():
    return build()


def test_deterministic(bank):
    snapshot = deepcopy(bank)
    assert build() == snapshot
    assert bank == snapshot


def test_schema_and_exact_balance(bank):
    assert isinstance(bank, list)
    assert len(bank) == 3920
    ids = set()
    counts = Counter()
    for pair in bank:
        assert isinstance(pair, dict)
        for field in ("id", "lang", "split", "family", "world", "kind"):
            assert isinstance(pair[field], str) and pair[field].strip(), (field, pair)
        assert pair["id"] not in ids, pair["id"]
        ids.add(pair["id"])
        counts[pair["lang"], pair["split"], pair["family"], pair["kind"]] += 1
        items = pair["items"]
        assert isinstance(items, list) and len(items) == 2, pair["id"]
        for item in items:
            assert isinstance(item, dict)
            assert set(item) == {"passage", "question", "answer"}, pair["id"]
            for value in item.values():
                assert isinstance(value, str) and value.strip(), pair["id"]
                assert not MARKER.search(value), (pair["id"], value)

    assert counts == {
        (lang, split, family, kind): n
        for lang in LANGS
        for split, kinds in COUNTS.items()
        for family in FAMILIES
        for kind, n in kinds.items()
    }


def _tokens(text):
    return Counter(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", text).casefold()))


def _prompt(item):
    return item["passage"], item["question"]


def test_edits_and_matched_controls(bank):
    changed = Counter()
    stable = Counter()
    for pair in bank:
        left, right = pair["items"]
        key = pair["lang"], pair["split"], pair["family"], pair["world"]
        assert _prompt(left) != _prompt(right), pair["id"]
        if pair["kind"] == "stable":
            assert left["answer"] == right["answer"], pair["id"]
            stable[key] += 1
        else:
            assert left["answer"] != right["answer"], pair["id"]
            if pair["split"] != "sanity":
                changed[key] += 1
            if pair["kind"] == "bag":
                assert left["question"] == right["question"], pair["id"]
                assert _tokens(left["passage"]) == _tokens(right["passage"]), pair["id"]
    assert stable == changed


def test_consistent_answers_and_disjoint_splits(bank):
    answers = {}
    prompt_splits = {}
    world_splits = {}
    for pair in bank:
        split = pair["split"]
        world = pair["lang"], pair["world"]
        assert world_splits.setdefault(world, split) == split, world
        for item in pair["items"]:
            prompt = _prompt(item)
            assert answers.setdefault(prompt, item["answer"]) == item["answer"], pair["id"]
            assert prompt_splits.setdefault(prompt, split) == split, pair["id"]


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("split", COUNTS)
@pytest.mark.parametrize("family", ("polarity", "roles"))
def test_first_location_or_name_is_at_chance(bank, lang, split, family):
    hits = total = 0
    for pair in bank:
        if (pair["lang"], pair["split"], pair["family"], pair["kind"]) != (
            lang, split, family, "bag"
        ):
            continue
        answers = [item["answer"] for item in pair["items"]]
        for item in pair["items"]:
            passage = item["passage"].casefold()
            positions = [passage.index(answer.casefold()) for answer in answers]
            assert positions[0] != positions[1], pair["id"]
            first = answers[positions.index(min(positions))]
            hits += first == item["answer"]
            total += 1
    assert total == 2 * COUNTS[split]["bag"]
    assert hits * 2 == total
