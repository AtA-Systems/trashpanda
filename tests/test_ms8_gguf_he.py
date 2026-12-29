"""Synthetic CPU only: no assets, server, network, or candidate execution."""

import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import ms8_gguf_he as h
from scripts import ms8_humaneval as he
from scripts import ms8_wasi
from tests.test_ms8_gguf import graph, storage_log
from tests.test_ms8_gguf_code import result

pytestmark = pytest.mark.unit


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    rows = [
        {
            "task_id": f"HumanEval/{i}",
            "prompt": f"def f{i}():",
            "entry_point": f"f{i}",
            "test": "private checks",
            "canonical_solution": "private solution",
        }
        for i in range(164)
    ]
    monkeypatch.setattr(he, "items", lambda: rows)
    raw = tmp_path / "tokenizer.json"
    raw.write_bytes(b"{}")
    monkeypatch.setattr(h, "TOKENIZER_SHA", h.digest(b"{}"))
    ids = {
        h.code.render(he.prompt(r)): [
            151644,
            872,
            198,
            i,
            151645,
            198,
            151644,
            77091,
            198,
        ]
        for i, r in enumerate(rows)
    }
    ids[h.code.render(h.g.SMOKE)] = list(h.g.DIRECT_IDS)

    def tokenize(text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=ids[text])

    api = SimpleNamespace(__version__="0.22.2", Tokenizer=Mock())
    api.Tokenizer.from_str.return_value.encode = tokenize
    monkeypatch.setitem(sys.modules, "tokenizers", api)
    path = tmp_path / "panel"
    assert h.prepare(raw, path) == h.digest(path.read_bytes())
    assert path.stat().st_mode & 0o777 == 0o600
    assert b"private" not in path.read_bytes()
    panel = json.loads(path.read_bytes())
    assert [t["text"] for t in panel] == [he.prompt(r) for r in rows]
    return panel, raw


def test_controller_pins(prepared, tmp_path):
    panel, raw = prepared
    with pytest.raises(FileExistsError):
        h.prepare(raw, tmp_path / "panel")
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pin"):
        h.reference(raw, he.items())
    raw.write_bytes(b"{}")
    sys.modules["tokenizers"].__version__ = "other"
    with pytest.raises(ValueError, match="pin"):
        h.reference(raw, he.items())
    panel[-1]["ids"][3:4] = [1] * 1273
    with pytest.raises(ValueError, match="context"):
        h.validate(panel)
    panel[-1]["test"] = "forbidden"
    with pytest.raises(ValueError, match="fields"):
        h.validate(panel)


@pytest.fixture
def server(prepared, tmp_path, monkeypatch):
    panel, raw = prepared
    root = tmp_path / "work"
    root.mkdir()
    log = root / "server.log"
    original = h.code.generate
    runner = h.lifecycle(panel, tmp_path)
    state = SimpleNamespace(
        fault=None, calls=[], checked=0, report={"status": "failed"}, raw=raw
    )
    device = {"uuid": "fake", "free_mib": 15000}
    monkeypatch.setattr(h.g, "prepare", lambda *a: ("fake-server", {}))
    monkeypatch.setattr(h.g, "gpu", lambda: device)
    sock = Mock()
    sock.getsockname.return_value = ("127.0.0.1", 12345)
    monkeypatch.setattr(
        runner.socket,
        "socket",
        Mock(
            return_value=Mock(
                __enter__=Mock(return_value=sock), __exit__=Mock(return_value=False)
            )
        ),
    )
    proc = Mock(returncode=-15)
    proc.poll.return_value = None

    def launch(argv, **kwargs):
        assert argv[-2:] == ["--timeout", "3600"]
        kwargs["stdout"].write(
            (storage_log() + graph() + "listening on http://127.0.0.1:12345\n").encode()
        )
        return proc

    monkeypatch.setattr(h.subprocess, "Popen", launch)

    def watch(*, target, args, daemon):
        state.samples = args[2]
        return Mock(ident=1)

    monkeypatch.setattr(runner.threading, "Thread", watch)

    def request(port, key, path, body):
        if path == "/health":
            return {"status": "ok"}
        assert path == "/tokenize" and not state.calls
        assert body["add_special"] is False and body["parse_special"] is True
        j = state.checked
        state.checked += 1
        assert body["content"] == (
            "<|endoftext|>" if not j else h.code.render(panel[j - 1]["text"])
        )
        tokens = [151643] if not j else panel[j - 1]["ids"].copy()
        if j == 164 and state.fault == "pin":
            tokens[3] += 1
        return {"tokens": tokens}

    monkeypatch.setattr(h.g, "request", request)

    def complete(port, key, body):
        i = len(state.calls)
        assert state.checked == 165
        assert body == dict(h.code.payload(panel[i]["ids"]), n_predict=768, seed=42)
        state.calls.append(body)
        state.samples.append((time.monotonic(), 12000, 12345))
        if i == 0 and state.fault != "first":
            with log.open("a") as f:
                f.write(graph(9) + graph())
        if i == 1 and state.fault == "timeout":
            raise TimeoutError
        if i == 163 and state.fault == "cpu":
            with log.open("a") as f:
                f.write(graph().replace("CUDA0 #", "CPU #"))
        reply = result(body)
        if state.fault == "cache":
            reply["timings"]["cache_n"] = 1
        return reply

    runner.complete = complete

    def run():
        try:
            runner.pilot(root, tmp_path, device, state.report, "secret-key")
        finally:
            proc.terminate.assert_called_once()
            assert h.code.generate is original and h.code.TIMEOUT == 1800
            (tmp_path / "report.json").write_bytes(h.encode(state.report))

    state.run = run
    return state


def test_complete_and_grade(server, tmp_path, monkeypatch, capsys):
    grade = Mock(return_value="pass")
    monkeypatch.setattr(ms8_wasi, "grade", grade)
    server.run()
    grade.assert_not_called()
    err = capsys.readouterr().err
    assert err.endswith("validated 164/164\n") and "synthetic" not in err
    assert server.report["first_scheduler"]["embedding_kib"] == [72, 8]
    assert "synthetic" not in str(server.report)
    assert (tmp_path / "000.json").stat().st_mode & 0o777 == 0o600
    assert h.score(tmp_path, server.raw, "assets")["correct"] == 164
    assert grade.call_count == 164
    grade.assert_called_with("synthetic inert text", "private checks", "f163", "assets")
    grade.reset_mock()
    (tmp_path / "163.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="record digest"):
        h.score(tmp_path, server.raw, "assets")
    grade.assert_not_called()


@pytest.mark.parametrize(
    "fault,calls,records",
    [
        ("pin", 0, 0),
        ("timeout", 2, 1),
        ("cache", 1, 1),
        ("first", 1, 1),
        ("cpu", 164, 164),
    ],
)
def test_stop_no_retry_or_partial_score(
    server, tmp_path, monkeypatch, fault, calls, records
):
    server.fault = fault
    with pytest.raises((ValueError, TimeoutError)):
        server.run()
    assert len(server.calls) == calls
    assert len(list(tmp_path.glob("???.json"))) == records
    grade = Mock()
    monkeypatch.setattr(ms8_wasi, "grade", grade)
    with pytest.raises(ValueError, match="incomplete"):
        h.score(tmp_path, server.raw, "assets")
    grade.assert_not_called()


def test_archive_limit(prepared, tmp_path, monkeypatch):
    runner = h.lifecycle(prepared[0], tmp_path)
    monkeypatch.setattr(h, "LOG_LIMIT", 10)
    log = tmp_path / "raw"
    log.write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="log budget"):
        runner.archive(log, tmp_path, "secret", {})
    assert (tmp_path / "server.log").read_bytes() == log.read_bytes()
