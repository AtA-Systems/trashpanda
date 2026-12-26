import json

import pytest

from scripts import ms8_quant_arc as q
from scripts.ms8_choice import Panel

pytestmark = pytest.mark.unit


def test_matched_changes(tmp_path):
    pytest.importorskip("numpy")
    panel = Panel("data", "input", 10)
    rows = [
        {
            "question_id": str(i),
            "options": ["a", "b", "c"],
            "answer": "A",
            "category": "science",
        }
        for i in range(2)
    ]

    def sample(arm):
        path = tmp_path / arm
        quant = arm.startswith("Q")
        head = {
            "combo": arm,
            "dataset": "data",
            "input_sha256": "input",
            "seed": 42,
            "transformers": "4.57.6",
            "load_s": 2,
            "prepare_s": 1,
            "gpu": "Tesla T4",
            "parameters": 4022468096,
        }
        if quant:
            head["nf4"] = {"parameters": head["parameters"]}
        data = [
            head,
            {"id": "0", "tokens": 5, "scores": [2, 0, 1]},
            {"id": "1", "tokens": 5, "scores": [0, 2, 1] if quant else [2, 0, 1]},
            {"total_s": 7 if quant else 5, "peak_bytes": (4 if quant else 8) * 2**30},
        ]
        path.write_text("\n".join(map(json.dumps, data)))
        return path

    candidate = sample("Q4TIT")
    ref = sample("TIT")
    result = q.compare(candidate, [ref], rows, panel)
    contrast = result["against"]["TIT"]
    assert (
        contrast["delta_pp"] == -50
        and contrast["peak_gib_delta"] == -4
        and contrast["throughput_ratio"] == 0.5
    )
    assert result["tokens_s"] == 2.5
    with pytest.raises(ValueError):
        q.compare(candidate, [candidate], rows, panel)
    with pytest.raises(ValueError):
        q.compare(ref, [], rows, panel)
    with pytest.raises(ValueError):
        q.compare(sample("Q14III"), [], rows, panel)
