"""CPU only. No server, model, downloads or candidate execution."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import ms8_gguf_maintenance as m
from scripts import ms8_repair as repair
from scripts import ms8_transfer14
from tests.test_ms8_gguf import graph, storage_log
from tests.test_ms8_gguf_code import result

pytestmark = pytest.mark.unit
TOKENIZER = Path("runs/he39/tokenizer.json")


@pytest.mark.parametrize("fresh", [False, True])
def test_local_cpu_pins(tmp_path, fresh):
    if not TOKENIZER.is_file():
        pytest.skip("optional local 037 tokenizer")
    pytest.importorskip("tokenizers")
    path = tmp_path / "panel"
    assert (
        m.prepare(TOKENIZER, path, fresh=fresh) == m.PINS["033" if fresh else "030/031"]
    )
    tasks = json.loads(path.read_bytes())
    assert max(len(t["ids"]) for t in tasks) == (352 if fresh else 304)


@pytest.fixture(params=[False, True], ids=["original", "fresh"])
def panel(request, tmp_path, monkeypatch):
    fresh = request.param
    rows = ms8_transfer14.panel() if fresh else repair.panel()
    name = "033" if fresh else "030/031"
    raw = tmp_path / "tokenizer.json"
    raw.write_bytes(b"{}")
    monkeypatch.setattr(m.he, "TOKENIZER_SHA", m.he.digest(b"{}"))
    tokens = {m.he.code.render(m.g.SMOKE): list(m.g.DIRECT_IDS)}
    expected = []
    for i, (case, style) in enumerate(rows):
        text = repair.messages(case, style)[0]["content"]
        assert case.hidden not in text
        ids = [151644, 872, 198, i, 151645, 198, 151644, 77091, 198]
        tokens[m.he.code.render(text)] = ids
        expected.append({"task_id": f"{case.key}/{style}", "text": text, "ids": ids})

    def encode(text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=tokens[text])

    api = SimpleNamespace(__version__="0.22.2", Tokenizer=Mock())
    api.Tokenizer.from_str.return_value.encode = encode
    monkeypatch.setitem(sys.modules, "tokenizers", api)
    pin = m.he.digest(m.he.encode(expected))
    monkeypatch.setitem(m.PINS, name, pin)
    path = tmp_path / "panel"
    assert m.prepare(raw, path, fresh=fresh) == pin
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_bytes()) == expected
    assert len(expected) == 24
    return SimpleNamespace(tasks=expected, raw=raw, name=name, fresh=fresh, rows=rows)


def test_reject_drift(panel, tmp_path):
    with pytest.raises(FileExistsError):
        m.prepare(panel.raw, tmp_path / "panel", fresh=panel.fresh)
    with pytest.raises(ValueError, match="unknown maintenance"):
        m.validate(panel.tasks[::-1])
    panel.tasks[0]["hidden"] = "forbidden"
    with pytest.raises(ValueError, match="unknown maintenance"):
        m.validate(panel.tasks)
    panel.raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenizer pin"):
        m.reference(panel.raw, fresh=panel.fresh)


@pytest.fixture
def server(panel, tmp_path, monkeypatch):
    vm = m.adapter()
    runner = vm.lifecycle(panel.tasks, tmp_path)
    assert runner.TIMEOUT == 4800 and m.he.CAP == 768 and m.he.N == 164
    log = tmp_path / "raw"
    log.write_text(storage_log() + graph())
    samples = []
    report = {"status": "failed", "storage": m.g.placement(log.read_text())}
    grade = Mock(return_value="pass")
    monkeypatch.setattr(repair, "grade", grade)
    state = SimpleNamespace(checked=0, calls=0, fault=None, grade=grade, panel=panel)

    def call(path, body):
        if path == "/tokenize":
            assert not state.calls
            i = state.checked
            state.checked += 1
            text = (
                m.he.code.render(panel.tasks[i - 1]["text"]) if i else "<|endoftext|>"
            )
            assert body == {
                "content": text,
                "add_special": False,
                "parse_special": True,
            }
            if i == 24 and state.fault == "tokens":
                return {"tokens": []}
            return {"tokens": panel.tasks[i - 1]["ids"] if i else [151643]}
        assert path == "/completion" and state.checked == 25
        i = state.calls
        state.calls += 1
        assert body == dict(m.he.code.payload(panel.tasks[i]["ids"]), n_predict=1024)
        samples.append((time.monotonic(), 12345, 12345))
        if not i:
            first = graph(64) + graph(23) + graph() + graph()
            if state.fault == "graph":
                first = first.replace("FLASH_ATTN", "OTHER", 1)
            with log.open("a") as f:
                f.write(first)
        if i == 1 and state.fault == "timeout":
            raise TimeoutError
        response = result(body)
        if i:
            response["content"] += "\n" + response["content"]
        return response

    def run():
        runner.generate(call, log, samples, report, time.monotonic())
        full = runner.archive(log, tmp_path, "secret", report)
        report["full_splits_nodes"] = m.g.assignments(full)
        report["status"] = "generation_complete_ungraded"
        (tmp_path / "report.json").write_bytes(m.he.encode(report))
        return report

    state.run = run
    state.score = lambda: m.score(tmp_path, panel.raw, fresh=panel.fresh)
    return state


def test_all_graphs_and_first_answers(server, tmp_path, capsys):
    report = server.run()
    assert server.calls == 24
    assert report["first_scheduler"]["embedding_kib"] == [512, 184, 8, 8]
    assert capsys.readouterr().err.endswith("validated 24/24\n")
    assert (tmp_path / "000.json").stat().st_mode & 0o777 == 0o600
    server.grade.assert_not_called()
    server.grade.side_effect = ["pass", "assertion", "runtime"] + ["pass"] * 42
    scores = server.score()
    assert scores["panel"] == server.panel.name
    assert scores["public"] == {"format": 1, "runtime": 1, "pass": 22}
    assert scores["full"] == {"format": 1, "assertion": 1, "runtime": 1, "pass": 21}
    assert scores["by_style"]["negative"]["hidden_failure"] == 1
    assert [(r["key"], r["style"]) for r in scores["verdicts"]] == [
        (c.key, s) for c, s in server.panel.rows
    ]
    assert server.grade.call_count == 45
    for i, hidden in enumerate((False, True)):
        args = server.grade.call_args_list[i].args
        assert args[1:] == (
            repair.checks(server.panel.rows[1][0], hidden),
            "candidate",
            repair.ASSETS,
        )
    server.grade.reset_mock()
    (tmp_path / "023.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="record digest"):
        server.score()
    server.grade.assert_not_called()


@pytest.mark.parametrize(
    "fault,calls,records", [("tokens", 0, 0), ("graph", 1, 1), ("timeout", 2, 1)]
)
def test_fail_closed(server, tmp_path, fault, calls, records):
    server.fault = fault
    with pytest.raises((TimeoutError, ValueError)):
        server.run()
    assert server.calls == calls
    assert len(list(tmp_path.glob("???.json"))) == records
    server.grade.assert_not_called()
