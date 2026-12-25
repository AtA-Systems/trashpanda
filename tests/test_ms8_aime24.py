import json

import pytest

from scripts import ms8_aime24 as a

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("arm", a.ARMS)
def test_receipt(tmp_path, arm):
    path = tmp_path / "predictions"
    rows = [{"id": i, "answer": "025"} for i in range(60, 90)]
    data = [
        {
            "arm": arm,
            "dataset": a.SHA,
            "gpu": "Tesla T4",
            "seed": 42,
            "parameters": 4022468096,
            "inputs": "f" * 64,
            "load_s": 2,
        },
        *[
            {
                "id": i,
                "tokens": a.CAP,
                "eos": False,
                "prediction": 25,
                "digest": "0" * 64,
            }
            for i in range(60, 90)
        ],
        {"total_s": 3, "peak_bytes": 1},
    ]

    def check():
        path.write_text("\n".join(map(json.dumps, data)))
        return a.score(path, rows)[0]

    assert check()["correct"] == check()["capped"] == 30
    data[1].update(prediction=None, eos=True, tokens=22)
    assert check()["invalid"] == 1 and check()["correct"] == 29
    data[1]["eos"] = False
    with pytest.raises(ValueError):
        check()
    data[1].update(eos=True, id=61)
    with pytest.raises(ValueError):
        check()
    del data[1]
    with pytest.raises(ValueError):
        check()


def test_box():
    assert a.extract(r"\boxed{93} then \boxed{025}") == 25
    assert a.extract(r"\boxed{1000}") is None
