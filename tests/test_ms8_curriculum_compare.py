import pytest

from scripts import ms8_curriculum_compare as compare


@pytest.mark.parametrize("method", compare.METHODS)
@pytest.mark.parametrize(
    ("wins", "losses", "signal"),
    [(0, 0, False), (6, 0, False), (7, 0, True), (0, 7, False)],
)
def test_contrast(method, wins, losses, signal, monkeypatch):
    def fixture(arm):
        _, data = compare.pairs.load("stock")
        study = compare.pairs.study
        with study.adapter():
            data["header"]["deployment"] = study.gen.deployment(arm, study.pin(arm))
        start, stop = (0, wins) if arm.endswith("wide") else (wins, wins + losses)
        for i, row in enumerate(data["records"]):
            row["first"].update(
                public="pass", full="pass" if start <= i // 2 < stop else "assertion"
            )
        data["both"] = sorted(
            row["key"] for row in data["records"][2 * start : 2 * stop : 2]
        )
        return arm, data

    monkeypatch.setattr(compare, "load", fixture)
    result = compare.contrast(method)
    assert result["positive_signal"] is signal
    assert result["individual_full_delta"] == 2 * (wins - losses)
    assert result["ties"] == 24 - wins - losses


def test_paths(monkeypatch):
    for arm in ("stock", "copied-repeat"):
        assert compare.load(arm) == compare.pairs.load(arm)
    with pytest.raises(ValueError):
        compare.load("copied512")
    with pytest.raises(ValueError):
        compare.contrast("stock")
    monkeypatch.setattr(
        compare.Path, "read_bytes", lambda path: ('"' + path.name + '"').encode()
    )
    for arm in compare.NEW:
        assert compare.load(arm)[1] == f"COG-EXP-050-{arm}.json"
    assert compare.load("lora-wide")[1] == "COG-EXP-049-lora-wide.json"
