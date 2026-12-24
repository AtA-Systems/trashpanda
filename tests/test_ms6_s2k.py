"""Exercise the same entrypoint with deterministic readers and a separate scoring key."""

import json
from pathlib import Path

import pytest
import torch

from scripts import ms6_s2k as app

pytestmark = pytest.mark.unit
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/reader-swap.json"


class FixtureReader:
    def __init__(self, reader_id):
        self.reader_id = reader_id
        self.supports_no_answer = app.reader_models.SUPPORTS_NO_ANSWER[reader_id]
        self.cache_bytes = 0

    def answer(self, passage, question):
        if question == "Missing?" and self.supports_no_answer:
            return app.NoAnswer()
        if question == "Other?":
            return app.Quote("B", 2, 3)
        # Well-formed but wrong offset for the 'Missing?' case.
        return app.Quote(passage[0], 0, 1)


@pytest.fixture
def factory(tmp_path, monkeypatch):
    for name, files in app.reader_models.PINS.items():
        (tmp_path / name).mkdir()
        for filename in files:
            (tmp_path / name / filename).touch()
    monkeypatch.setattr(
        app.reader_models, "load_reader", lambda name, root: FixtureReader(name)
    )
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            yield tmp_path
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic)


def test_run_and_replay(factory, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(app, "revision", lambda: "fixture")
    path = app.run(EXAMPLE, factory, "minilm", factory)
    monkeypatch.setattr(app.reader_models, "load_reader", None)
    header, items, footer = app.replay(EXAMPLE, path)
    assert header["git_commit"] == "fixture"
    assert header["hf_hub_offline"] == "1" and header["rss_unit"]
    assert header["common"]["runner"] and header["common"]["consumer"]
    assert items[-1]["display"]["citation"]["source_id"] == "demo-a-copy"
    assert footer["count"] == 6
    with pytest.raises(FileExistsError):
        app.run(EXAMPLE, factory, "minilm", factory)
    tampered = factory / "tamper.jsonl"
    for row, k, v in [
        (0, "reader", "densephrases"),
        (0, "supports_no_answer", False),
        (1, "index", 5),
        (1, "display", {}),
        (1, "result", {}),
        (-1, "count", 0),
    ]:
        data = [json.loads(x) for x in path.read_text().splitlines()]
        data[row][k] = v
        tampered.write_text("".join(json.dumps(x) + "\n" for x in data))
        with pytest.raises(ValueError):
            app.replay(EXAMPLE, tampered)
    changed = factory / "requests.json"
    changed.write_bytes(EXAMPLE.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        app.replay(changed, path)


def test_wrong_reader_fails_before_questions(factory, monkeypatch):
    monkeypatch.setattr(
        app.reader_models, "load_reader", lambda name, root: FixtureReader("minilm")
    )
    with pytest.raises(ValueError, match="Wrong reader"):
        app.run(EXAMPLE, factory, "densephrases", factory)
    assert (
        json.loads((factory / "densephrases.jsonl").read_text())["error"]
        == "ValueError"
    )


def test_reader_failure_is_preserved(factory, monkeypatch):
    def broken(*args):
        raise RuntimeError("model failure")

    monkeypatch.setattr(FixtureReader, "answer", broken)
    with pytest.raises(RuntimeError):
        app.run(EXAMPLE, factory, "densephrases", factory)
    path = factory / "densephrases.jsonl"
    assert "RuntimeError" in path.read_text()
    with pytest.raises(ValueError):
        app.replay(EXAMPLE, path)


def test_compare_uses_no_key_during_inference(factory):
    docs = []
    answers = {}
    for i in range(12):
        source = str(i)
        text = chr(97 + i) + " B"
        docs.append(
            {
                "source_id": source,
                "url": "https://example.org/" + source,
                "passage": text,
                "questions": ["Shared?", "Other?", "Rephrased?", "Missing?"],
            }
        )
        answers[source] = {
            "pair": i // 2,
            "kind": ("name", "date", "quantity")[i // 4],
            "ranges": [[[0, 1]], [[2, 3]], [[0, 1]], []],
        }
    path = factory / "requests.json"
    path.write_text(json.dumps(docs))
    for name in app.reader_models.PINS:
        app.run(path, factory, name, factory)
    key = {"requests": app.sha(path), "answers": answers}
    keypath = factory / "key.json"
    keypath.write_text(json.dumps(key))
    stats = app.compare(path, factory, keypath)["readers"]
    a = stats["minilm"]
    b = stats["densephrases"]
    assert a["header"]["common"] == b["header"]["common"]
    assert (
        a["direct"] == b["direct"] == 24
        and a["both_wordings"] == b["both_wordings"] == 12
    )
    assert a["unsupported_declines"] == 12 and b["unsupported_quotes"] == 12
    assert not b["traces"]["0"]["correct"][3]
    answers["0"]["ranges"][0] = [[0, 99]]
    with pytest.raises(ValueError, match="range"):
        app.validate_key(path, key)
    docs[0]["gold"] = "leak"
    path.write_text(json.dumps(docs))
    with pytest.raises(ValueError):
        list(app.requests(path))
