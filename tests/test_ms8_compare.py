import pytest

from scripts.ms8_compare import compare


def receipt(name):
    return [
        {
            "combo": name,
            "gpu": "Tesla T4",
            "seed": 42,
            "transformers": "4.57.6",
            "bytes": 100,
        },
        {"load_s": 1, "parameters": 1},
        *(
            {
                "id": i,
                "prediction": i,
                "tokens": 10,
                "digest": "f" * 64,
                "elapsed_s": i + 1,
            }
            for i in range(1, 31)
        ),
        {"total_s": 35, "peak_bytes": 90},
    ]


def test_paired():
    records = [receipt(n) for n in ["III", "TTT", "ITI"]]
    records[0][2].update(prediction=None, tokens=4096)
    records[2][3]["prediction"] = 0
    result = compare(records, list(range(1, 31)))
    assert result["diagnostics"]["III"]["invalid_at_cap"] == 1
    assert result["paired"]["ITI minus III"]["wins"] == 1
    assert result["paired"]["ITI minus III"]["losses"] == 1
    assert result["paired"]["ITI minus TTT"]["wins"] == 0


@pytest.mark.parametrize(
    "change",
    [{"id": 2}, {"prediction": False}, {"tokens": 4097}, {"elapsed_s": 10}],
)
def test_reject(change):
    r = receipt("III")
    r[2].update(change)
    with pytest.raises(ValueError):
        compare([r], list(range(1, 31)))
