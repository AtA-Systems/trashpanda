import pytest

from scripts import ms8_cases, ms8_fresh, ms8_traincases
from scripts import ms8_holdout as h


def test_split():
    panel = h.panel()
    assert len(panel) == 48
    earlier = [
        *h.gen.cases(),
        *ms8_cases.cases(),
        *ms8_fresh.cases(),
        *ms8_traincases.cases(),
    ]
    requests = {h.gen.repair.request(c, s) for c, s in panel}
    assert len(requests) == 48
    assert not requests.intersection(
        h.gen.repair.request(c, s) for c in earlier for s in ("plain", "negative")
    )
    assert all(
        c.public.strip() in h.gen.repair.request(c, s)
        and c.hidden.strip() not in h.gen.repair.request(c, s)
        for c, s in panel
    )


def test_scope(tmp_path):
    old = h.gen.panel
    path = tmp_path / "raw"
    path.write_text("{}")
    with pytest.raises(ValueError, match="record count"):
        h.receipt(path)
    assert h.gen.panel is old


@pytest.mark.parametrize(
    "case", [c for c, s in h.panel() if s == "plain"], ids=lambda c: c.key
)
def test_both_modules(case):
    def check(files, hidden):
        text = "\n".join(
            f"```python\n{files[name].rstrip()}\n```" for name in case.files
        )
        return h.gen.repair.verdict(case, text, hidden)

    assert check(case.files, False) not in ("format", "pass")
    assert check(case.solution, True) == "pass"
    for name in case.files:
        assert check({**case.files, name: case.solution[name]}, True) not in (
            "format",
            "pass",
        )
