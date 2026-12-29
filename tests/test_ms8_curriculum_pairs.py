from copy import deepcopy

import pytest

from scripts import ms8_curriculum_pairs as pairs


def test_issue_unit():
    stock = pairs.load("stock")
    candidate = deepcopy(stock[1])
    arm = "lora-wide"
    with pairs.study.adapter():
        candidate["header"]["deployment"] = pairs.study.gen.deployment(
            arm, pairs.study.pin(arm)
        )
    for r in candidate["records"]:
        r["first"].update(public="pass", full="pass", sha256="a" * 64)
    candidate["both"] = sorted({r["key"] for r in candidate["records"]})
    out = pairs.compare((arm, candidate), stock)
    assert len(out["wins"]) == 23 and out["losses"] == [] and out["ties"] == 1
    assert out["exact_two_sided"] == 2 / 2**23 and out["identical_answers"] == 0
    assert pairs.compare(stock, stock)["exact_two_sided"] == 1
    candidate["records"][0]["first"]["full"] = "assertion"
    with pytest.raises(ValueError, match="paired count"):
        pairs.checked(arm, candidate)


@pytest.mark.parametrize("fault", ["truncated", "swapped", "pin", "tokens", "public"])
def test_mismatch(fault):
    arm, data = pairs.load("stock")
    rows = data["records"]
    if fault == "truncated":
        rows.pop()
    if fault == "swapped":
        rows[0], rows[1] = rows[1], rows[0]
    if fault == "pin":
        data["header"]["deployment"]["step"] = 256
    if fault == "tokens":
        data["header"]["prompt_sha256"] = "b" * 64
    if fault == "public":
        rows[0]["first"].update(public="syntax", full="pass")
    with pytest.raises(ValueError):
        pairs.checked(arm, data)
