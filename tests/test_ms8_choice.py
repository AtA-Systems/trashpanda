import pytest

from scripts.ms8_choice import batches, prompt, score


def question(i):
    return {
        "question_id": i,
        "question": "Which?",
        "options": ["x", "y", "z"],
        "answer_index": 1,
        "answer": "B",
        "category": "test",
        "cot_content": "PRIVATE",
    }


def test_choice():
    assert (
        prompt(question(1))
        == "Choose the best answer.\nWhich?\nA. x\nB. y\nC. z\nAnswer:"
    )
    result = score(
        [{"id": "2", "scores": [1, 1, 0]}, {"id": "1", "scores": [0, 2, 1]}],
        [question(1), question(2)],
    )
    assert result["accuracy"] == 50 and result["categories"] == {"test": [1, 2]}


@pytest.mark.parametrize(
    "predictions",
    [
        [],
        [{"id": "1", "scores": [0, 1, 0]}] * 2,
        [{"id": "1", "scores": [1, 0]}],
        [{"id": "1", "scores": [1, 0, float("nan")]}],
    ],
)
def test_bad_predictions(predictions):
    with pytest.raises(ValueError):
        score(predictions, [question(1)])


def test_batches_keep_long_items():
    examples = [([0] * n, str(n), 3) for n in (6, 5, 4, 12)]
    assert [
        [len(ids) for ids, _, _ in batch] for batch in batches(examples, budget=10)
    ] == [[4, 5], [6], [12]]


def test_input_guard():
    from scripts.ms8_choice import LETTER_IDS, verify_inputs

    with pytest.raises(ValueError, match="choice tokens"):
        verify_inputs([], [[i] for i in reversed(LETTER_IDS)])
    with pytest.raises(ValueError, match="question mismatch"):
        verify_inputs([], [[i] for i in LETTER_IDS])


def test_paired_by_id():
    from scripts.ms8_choice import paired

    candidate = {"1": 1, "2": 0, "3": 1, "4": 1}
    parent = {"4": 1, "3": 0, "2": 1, "1": 0}
    result = paired(candidate, parent)
    assert result == paired(candidate, parent)
    assert (result["wins"], result["losses"], result["ties"]) == (2, 1, 1)
    assert result["delta_pp"] == 25
    assert paired(candidate, candidate)["ci95_pp"] == [0, 0]
    with pytest.raises(ValueError, match="unmatched"):
        paired(candidate, {"1": 1})


def test_receipt(tmp_path):
    import json

    from scripts.ms8_choice import INPUT_SHA, TEST_SHA256, receipt

    path = tmp_path / "synthetic.jsonl"
    records = [
        {
            "dataset": TEST_SHA256,
            "input_sha256": INPUT_SHA,
            "combo": "ITI",
            "gpu": "Tesla T4",
            "seed": 42,
            "transformers": "4.57.6",
            "load_s": 1,
            "prepare_s": 1,
        },
        {"id": "1", "tokens": 2388569, "scores": [0, 2, 1]},
        {"peak_bytes": 100, "total_s": 3},
    ]
    path.write_text("\n".join(map(json.dumps, records)))
    name, solved, result = receipt(path, [question(1)])
    assert name == "ITI" and solved == {"1": 1} and result["accuracy"] == 100
    records[0]["input_sha256"] = "changed"
    path.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="invalid receipt"):
        receipt(path, [question(1)])
