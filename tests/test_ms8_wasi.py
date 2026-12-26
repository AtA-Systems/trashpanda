"""Synthetic only. No downloads, benchmark inputs, models or native candidates."""

import pytest

from scripts import ms8_wasi as wasi


@pytest.mark.unit
def test_bad_archive_rejected_offline(tmp_path):
    (tmp_path / "python.zip").write_bytes(b"not the pinned release")
    with pytest.raises(ValueError, match="SHA-256"):
        wasi.setup(tmp_path)


@pytest.fixture
def grade():
    pytest.importorskip("wasmtime")
    if not (wasi.ASSETS / "python.zip").exists():
        pytest.skip("run python3 scripts/ms8_wasi.py setup first")

    def evaluate(source, tests="def check(candidate): assert candidate() == 7"):
        return wasi.grade(source, tests, "answer", wasi.ASSETS)

    return evaluate


@pytest.mark.acceptance
@pytest.mark.parametrize(
    ("source", "result"),
    [
        (
            "from typing import List\nimport math\ndef answer(): return math.isqrt(49)",
            "pass",
        ),
        ("def answer(): return 8", "assertion"),
        ("def answer(:", "syntax"),
        ("def answer(): return 1/0", "runtime"),
        ("raise SystemExit(0)", "runtime"),
        ("import os; os._exit(0)", "runtime"),
        ("import os; os._exit(44)", "runtime"),
        ("import time; time.sleep(1)\ndef answer(): return 7", "runtime"),
        ('print("hello")\ndef answer(): return 7', "pass"),
        ('print("pass"); print("assertion"); raise ValueError', "runtime"),
        ("def answer():\n    while True: pass", "timeout"),
        ("def answer(): return len(bytearray(160 << 20))", "runtime"),
        ('print("x" * 70000)\ndef answer(): return 7', "runtime"),
    ],
)
def test_outcomes(grade, source, result):
    assert grade(source) == result


@pytest.mark.acceptance
def test_fresh_state_and_original_check(grade):
    assert (
        grade(
            "import builtins; builtins.changed = 1\ndef answer(x): return x + 1",
            "def check(fn): assert fn(5) == 6",
        )
        == "pass"
    )
    assert (
        grade('import builtins\ndef answer(): return getattr(builtins, "changed", 7)')
        == "pass"
    )


@pytest.mark.acceptance
def test_capabilities(grade, tmp_path, monkeypatch):
    secret = tmp_path / "private"
    secret.write_text("host only")
    monkeypatch.setenv("WASI_TEST_SECRET", "host only")
    assert (
        grade(f"""
import os, sys

def answer():
    assert sys.platform == 'wasi' and not os.environ
    assert not os.path.exists({str(secret)!r})
    for path in ('local', '/usr/local/lib/python3.15/probe',
                 '/usr/local/lib/python3.15/ast.py'):
        try:
            open(path, 'w').close()
        except OSError:
            continue
        raise AssertionError('writable filesystem')
    try:
        import socket
        socket.socket()
    except (ImportError, OSError, AttributeError):
        return 7
    raise AssertionError('socket available')
""")
        == "pass"
    )


@pytest.mark.acceptance
def test_epoch_deadline_and_recovery(grade, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(wasi, "_SECONDS", 0.05)
        patch.setattr(wasi, "_FUEL", 10**12)
        assert grade("while True: pass") == "timeout"
    assert grade("def answer(): return 7") == "pass"
