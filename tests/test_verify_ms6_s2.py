import json
from pathlib import Path

import pytest

from scripts.verify_ms6_s2 import verify

pytestmark = pytest.mark.unit


def test_matrix_and_recovery():
    path = Path(__file__).resolve().parents[1] / "reports/cognition/COG-EXP-020S2-10m.json"
    data = json.loads(path.read_bytes())
    assert verify(data)["improved_all_groups"]
    for key, value in [("after", "bad"), ("bytes", 0)]:
        with pytest.raises(ValueError):
            verify({**data, "recovery": {**data["recovery"], key: value}})
    with pytest.raises(ValueError):
        verify({**data, "trajectories": data["trajectories"][:-1]})
    data["trajectories"][0]["segments"][1]["from_step"] += 1
    with pytest.raises(ValueError):
        verify(data)
