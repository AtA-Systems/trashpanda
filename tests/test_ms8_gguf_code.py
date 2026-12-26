"""CPU fixtures only. No network, CUDA, real server or candidate execution."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import ms8_gguf_code as code
from scripts import ms8_wasi
from tests.test_ms8_gguf import T4, graph, storage_log

pytestmark = pytest.mark.unit
g = code.g


def reference_check(raw):
    """Opt-in CPU pin reproduction with the bytes from COG-EXP-037-protocol.md."""
    import tokenizers

    assert tokenizers.__version__ == "0.22.2"
    assert hashlib.sha256(raw).hexdigest() == (
        "19564a48c4f71a2a1b937cce34c737a1e662b171c5f5d7edf641a15cd896f07d"
    )
    tokenizer = tokenizers.Tokenizer.from_str(raw.decode())
    for text, ids in zip(code.PROMPTS, code.IDS, strict=True):
        literal = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        assert code.render(text) == literal
        assert tokenizer.encode(literal, add_special_tokens=False).ids == list(ids)


def test_fixed_settings():
    call = Mock(side_effect=[{"tokens": [151643]}, {"tokens": list(g.DIRECT_IDS)}])
    base = g.fixed_prompt(call, g.SMOKE, 16, direct=True)
    assert len(set(code.PROMPTS)) == len(set(code.IDS)) == 3
    assert [len(ids) for ids in code.IDS] == [51, 54, 64]
    # Offline drift check for the exact literal/ID pairs verified by reference_check.
    pairs = [(code.render(p), ids) for p, ids in zip(code.PROMPTS, code.IDS)]
    assert hashlib.sha256(json.dumps(pairs).encode()).hexdigest() == (
        "abf82c10314ae193098b9544eafe20f2e363c226f1047ab4b51a7de1bc8a612e"
    )
    for ids in code.IDS:
        assert ids[:3] == (151644, 872, 198)
        assert ids[-5:] == (151645, 198, 151644, 77091, 198)
        assert code.payload(ids) == dict(base, prompt=list(ids), n_predict=256)


def test_long_bounded_request(monkeypatch):
    conn = Mock()
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = b"{}"
    factory = Mock(return_value=conn)
    monkeypatch.setattr(code.http.client, "HTTPConnection", factory)
    body = code.payload(code.IDS[0])
    assert code.complete(12345, "local", body) == {}
    factory.assert_called_once_with("127.0.0.1", 12345, timeout=code.TIMEOUT)
    assert code.TIMEOUT > 256 / 0.25
    assert conn.request.call_args.args[:2] == ("POST", "/completion")
    assert json.loads(conn.request.call_args.args[2]) == body
    response.read.assert_called_once_with(2**20 + 1)
    response.read.return_value = b"x" * (2**20 + 1)
    with pytest.raises(ValueError, match="oversized"):
        code.complete(12345, "local", body)
    assert conn.close.call_count == 2


def result(body):
    n = len(body["prompt"])
    return {
        "content": "```python\nsynthetic inert text\n```",
        "tokens": [1, 2, 151645],
        "tokens_predicted": 3,
        "stop": True,
        "truncated": False,
        "stop_type": "eos",
        "generation_settings": body,
        "tokens_evaluated": n,
        "timings": {
            "prompt_n": n,
            "predicted_n": 3,
            "cache_n": 0,
            "prompt_ms": 1,
            "predicted_ms": 2,
        },
    }


@pytest.fixture
def fake(monkeypatch, tmp_path):
    output = tmp_path / "evidence"
    secret = "abcdef01" * 8
    state = {"output": output, "calls": [], "fault": None}
    monkeypatch.setattr(code.platform, "system", lambda: "Linux")
    monkeypatch.setattr(code.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(code.platform, "platform", lambda: "fixture")
    monkeypatch.setattr(code.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(
        code.shutil, "disk_usage", Mock(return_value=Mock(free=30 * 1024**3))
    )
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path == Path("/proc/meminfo"):
            return "MemAvailable: 8000000 kB"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(code.secrets, "token_hex", lambda n: secret)
    monkeypatch.setattr(code.driver, "probe", Mock())
    monkeypatch.setattr(g, "gpu", Mock(return_value=g.parse_gpu(T4)))
    monkeypatch.setattr(g, "prepare", Mock(return_value=("server", g.BASE_ENV)))
    sock = Mock()
    sock.getsockname.return_value = (g.HOST, 12345)
    monkeypatch.setattr(
        code.socket,
        "socket",
        Mock(
            return_value=Mock(
                __enter__=Mock(return_value=sock), __exit__=Mock(return_value=False)
            )
        ),
    )
    proc = Mock(returncode=-15)
    proc.poll.return_value = None

    def launch(argv, *, cwd, **kwargs):
        assert argv == ["server", *g.options(12345), "--timeout", str(code.TIMEOUT)]
        state["log"] = cwd / "server.log"
        kwargs["stdout"].write(
            (
                storage_log()
                + graph()
                + "api_keys: ****ef01\n"
                + secret
                + "\nlistening on http://127.0.0.1:12345\n"
            ).encode()
        )
        return proc

    monkeypatch.setattr(code.subprocess, "Popen", Mock(side_effect=launch))
    watcher = Mock(ident=1)

    def watch(*, target, args, daemon):
        assert target is g.monitor
        state["samples"] = args[2]
        return watcher

    monkeypatch.setattr(code.threading, "Thread", watch)
    expected = {code.render(p): list(ids) for p, ids in zip(code.PROMPTS, code.IDS)}
    expected["<|endoftext|>"] = [151643]

    def request(port, key, path, body):
        assert port == 12345 and key == secret
        if path == "/health":
            return {"status": "ok"}
        assert path == "/tokenize" and not state["calls"]
        assert body["add_special"] is False and body["parse_special"] is True
        ids = expected[body["content"]].copy()
        if state["fault"] == "pin" and len(ids) == 64:
            ids[20] += 1
        if state["fault"] == "end" and len(ids) == 1:
            ids[0] = 151645
        return {"tokens": ids}

    def complete(port, key, body):
        i = len(state["calls"])
        assert body == code.payload(code.IDS[i])
        state["calls"].append(body)
        state["samples"].append((code.time.monotonic(), 12000, 20000))
        fault = state["fault"]
        with state["log"].open("a") as log:
            if i == 0 and fault != "no-first":
                log.write(graph(51) + graph())
            if i == 2 and fault == "later-cpu":
                log.write(graph().replace("CUDA0 #", "CPU #"))
        if i == 1 and fault == "timeout":
            raise TimeoutError(secret)
        reply = result(body)
        if i == 1 and fault == "cached":
            reply["timings"]["cache_n"] = 1
        return reply

    monkeypatch.setattr(g, "request", request)
    monkeypatch.setattr(code, "complete", complete)
    yield state
    code.driver.probe.assert_called_once_with()
    code.subprocess.Popen.assert_called_once()
    proc.terminate.assert_called_once()
    watcher.join.assert_called_once()
    assert output.stat().st_mode & 0o777 == 0o700
    assert {p.name for p in output.iterdir()} == {"report.json", "server.log"}
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in output.iterdir())
    raw = (output / "server.log").read_bytes()
    report = (output / "report.json").read_text()
    assert (
        secret not in report and secret.encode() not in raw and b"****ef01" not in raw
    )
    assert hashlib.sha256(raw).hexdigest() == json.loads(report)["log_sha256"]


def test_three_turns_reused_graphs_and_controller(fake, monkeypatch):
    grade = Mock(return_value="synthetic")
    monkeypatch.setattr(ms8_wasi, "grade", grade)
    code.main(["--run", str(fake["output"])])
    grade.assert_not_called()
    report = json.loads((fake["output"] / "report.json").read_text())
    assert report["first_scheduler"]["embedding_kib"] == [408, 8]
    assert report["full_splits_nodes"] == [3, 870]
    assert len(fake["calls"]) == len(report["turns"]) == 3
    for row in report["turns"]:
        assert row["validated"] and row["request_seconds"] >= 0
        assert row["response"]["timings"]["predicted_n"] == 3
    assert list(code.score(report, Path("assets"))) == [
        "bill_pages",
        "live_flags",
        "retry_at",
    ]
    for call, (name, tests) in zip(grade.call_args_list, code.REGRESSIONS, strict=True):
        assert call.args == ("synthetic inert text", tests, name, Path("assets"))
        assert tests.startswith("def check(candidate):") and tests.count("assert") >= 3
    report["turns"].reverse()
    with pytest.raises(ValueError, match="panel mismatch"):
        code.score(report, Path("assets"))
    assert grade.call_count == 3


@pytest.mark.parametrize(
    "fault,count",
    [
        ("pin", 0),
        ("end", 0),
        ("no-first", 1),
        ("cached", 2),
        ("timeout", 2),
        ("later-cpu", 3),
    ],
)
def test_stop_without_retry_and_preserve_evidence(fake, fault, count):
    fake["fault"] = fault
    with pytest.raises(SystemExit, match="pilot failed"):
        code.main(["--run", str(fake["output"])])
    report = json.loads((fake["output"] / "report.json").read_text())
    assert report["status"] == "failed"
    assert len(fake["calls"]) == len(report.get("turns", [])) == count
    if fault == "cached":
        assert not report["turns"][-1]["validated"]
        assert "response" in report["turns"][-1]
    if fault == "timeout":
        assert "response" not in report["turns"][-1]
        assert "request_seconds" in report["turns"][-1]


def test_no_root(monkeypatch):
    monkeypatch.setattr(code.os, "geteuid", lambda: 0)
    monkeypatch.setattr(code.driver, "probe", Mock())
    with pytest.raises(ValueError, match="unprivileged"):
        code.main(["--run", "unused"])
    code.driver.probe.assert_not_called()
