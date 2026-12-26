import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import ms8_dosegen as gen
from scripts import ms8_large

pytestmark = pytest.mark.unit
PIN = "a" * 64
ANSWER = "```python\n# private one\n```\n```python\n# private two\n```"


@pytest.mark.parametrize("arm", gen.ENDPOINTS)
def test_endpoint(monkeypatch, arm):
    mode, step = gen.ENDPOINTS[arm]
    old = step == 64 and mode != "copied"
    source = gen.specialize if old else gen.dose
    sha = gen.dose.PINS[mode] if old else PIN
    spec = source.plan(mode)
    state = {"plan": spec, "step": step}
    restore = Mock(return_value=state)
    monkeypatch.setattr(source, "restore", restore)
    assert gen.checkpoint(arm, "bundle", sha) is state
    restore.assert_called_once_with("bundle", sha, spec)
    assert gen.deployment(arm, sha)["intervention"] == (
        "target" if mode == "copied" else mode
    )
    state["step"] = 128
    with pytest.raises(ValueError, match="identity"):
        gen.checkpoint(arm, "bundle", sha)
    state.update(step=step, plan={})
    with pytest.raises(ValueError, match="identity"):
        gen.checkpoint(arm, "bundle", sha)


@pytest.mark.parametrize(
    "args",
    [
        ("stock", "bundle", None),
        ("stock", None, PIN),
        ("target64", "bundle", PIN),
        ("random512", None, PIN),
        ("copied64", "bundle", None),
        ("lora512", "bundle", "z" * 64),
        ("target128", "bundle", PIN),
    ],
)
def test_reject_checkpoint(args):
    with pytest.raises(ValueError):
        gen.checkpoint(*args)


@pytest.fixture
def stream(monkeypatch, capsys):
    # Stand-ins only: no torch, model, tokenizer, WASI assets or checkpoint files.
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        get_device_name=lambda i: "Tesla T4",
        synchronize=Mock(),
        memory_allocated=lambda: 10,
        max_memory_allocated=lambda: 11,
        reset_peak_memory_stats=Mock(),
    )
    torch = SimpleNamespace(
        cuda=cuda,
        manual_seed=Mock(),
        no_grad=nullcontext,
        version=SimpleNamespace(cuda="12"),
        __version__="2",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="4"))
    tok = Mock(eos_token_id=2, pad_token_id=0)
    tok.apply_chat_template.side_effect = lambda turns, **kw: turns[0]["content"]
    tok.decode.return_value = ANSWER

    class Inputs(dict):
        input_ids = SimpleNamespace(shape=(4, 5))

        def to(self, device):
            return self

    def tokenize(p, **kw):
        if isinstance(p, str):
            return {"input_ids": [len(p)]}
        assert len(p) == 4 and kw["padding"]
        return Inputs()

    tok.side_effect = tokenize

    class Output:
        def __getitem__(self, index):
            assert index == (slice(None), slice(5, None))
            return self

        def tolist(self):
            return [[9, 2, 0]] * 4

    generate = Mock(return_value=Output())
    load = Mock(return_value=(SimpleNamespace(generate=generate), tok))
    monkeypatch.setattr(ms8_large, "load", load)
    monkeypatch.setattr(
        gen.repair, "grade", Mock(side_effect=AssertionError("unexpected grading"))
    )
    gen.run("stock")
    torch.manual_seed.assert_called_once_with(42)
    load.assert_called_once_with("C14")
    assert generate.call_count == 6
    for call in generate.call_args_list:
        assert (
            call.kwargs["do_sample"] is False and call.kwargs["max_new_tokens"] == 1024
        )
    assert len(tok.apply_chat_template.call_args_list) == 24
    assert all(
        len(call.args[0]) == 1 for call in tok.apply_chat_template.call_args_list
    )
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def save(tmp_path, stream):
    path = tmp_path / "private.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in stream))
    return path


def test_receipt(tmp_path, monkeypatch, stream):
    first = stream[1]["first"]
    assert first == {"text": ANSWER, "tokens": 2, "eos": True}
    first.update(text="no blocks", tokens=1024, eos=False)
    grade = Mock(side_effect=["pass", "assertion"] + ["pass"] * 44)
    monkeypatch.setattr(gen.repair, "grade", grade)
    result = gen.receipt(
        save(tmp_path, stream), "stock", prompt_sha256=stream[0]["prompt_sha256"]
    )
    assert len(result["both"]) == 11
    assert result["records"][0]["first"]["public"] == "format"
    assert result["records"][1]["first"]["full"] == "assertion"
    assert grade.call_count == 46
    assert all(
        c.args[2:] == ("candidate", gen.repair.ASSETS) for c in grade.call_args_list
    )
    assert "private" not in json.dumps(result) and "no blocks" not in json.dumps(result)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop(3),
        lambda s: s.reverse(),
        lambda s: s.insert(2, s.pop(1)),
        lambda s: s[0]["deployment"].update(seed=41),
        lambda s: s[0].update(gpu="A100"),
        lambda s: s[0].update(load_s=float("nan")),
        lambda s: s[-1].update(peak_bytes=True),
        lambda s: s[-2].update(repair=None),
        lambda s: s[-2].update(prompt_sha=PIN),
        lambda s: s[-2]["first"].update(tokens=True),
        lambda s: s[-2]["first"].update(eos=False),
        lambda s: s[-2]["first"].update(public="pass"),
    ],
)
def test_validate_before_grading(tmp_path, stream, change):
    change(stream)
    with pytest.raises(ValueError):
        gen.receipt(save(tmp_path, stream), "stock")


def test_controller_pins(tmp_path, stream):
    path = save(tmp_path, stream)
    with pytest.raises(ValueError):
        gen.receipt(path, "stock", prompt_sha256=PIN)
    with pytest.raises(ValueError):
        gen.receipt(path, "copied64", PIN)
