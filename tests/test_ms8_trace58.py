from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_trace58 as trace


class Tokenizer:
    eos_token_id = 9
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        (message,) = messages
        assert message["role"] == "user"
        return "0" + message["content"] + "1"

    def __call__(self, texts, *, padding, add_special_tokens):
        assert not padding and not add_special_tokens
        return {"input_ids": [list(map(int, text)) for text in texts]}


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(2, 1)
        self.mlp.up_proj = torch.nn.Linear(2, 1)
        self.mlp.down_proj = torch.nn.Linear(1, 2)
        self.calls = []
        self.bad = None

    def forward(self, input_ids, attention_mask, position_ids, use_cache):
        assert not use_cache and not self.training and not torch.is_grad_enabled()
        assert torch.equal(position_ids, torch.arange(input_ids.size(1)) * attention_mask)
        self.calls.append((input_ids.data_ptr(), input_ids[:, 0].tolist()))
        x = input_ids.float()
        features = torch.stack([x, x + 1], -1)
        self.mlp.gate_proj(features)
        self.mlp.up_proj(features)
        self.mlp.down_proj(features[..., 1:])
        if self.bad is not None:
            x = x + (input_ids == self.bad)
        return SimpleNamespace(last_hidden_state=(x + 1).unsqueeze(-1))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.sizes = []

    def lm_head(self, hidden):
        assert len(hidden) <= 128
        return -(hidden - torch.arange(16)).abs()

    def generate(self, input_ids, attention_mask, **kw):
        assert torch.initial_seed() == 42 and not self.training
        assert not kw["do_sample"] and kw["num_beams"] == 1
        assert kw["max_new_tokens"] == 512
        assert kw["eos_token_id"] == 9 and kw["pad_token_id"] == 0
        self.sizes.append(len(input_ids))
        if len(input_ids) == 8:
            assert input_ids[0].tolist() == [0, 0, 2, 1]
            assert attention_mask[0].tolist() == [0, 1, 1, 1]
            assert attention_mask[1].tolist() == [1] * 4
        out = torch.full((len(input_ids), 512), 7)
        out[0, :3] = torch.tensor([2, 9, 0])
        return torch.cat([input_ids, out], 1)


def test_generate_left_pad_eos_and_cap():
    model, tok = Toy(), Tokenizer()
    prompts = ["2", "33"] + ["4"] * 7
    assert trace.inputs(tok, prompts[:2]) == [[0, 2, 1], [0, 3, 3, 1]]
    with torch.random.fork_rng(devices=[]):
        answers = trace.generate(model, tok, prompts)
    assert model.sizes == [8, 1]
    assert answers == [[2, 9]] + [[7] * 512] * 7 + [[2, 9]]


def test_fixed_cached_batches_move_failure_to_front():
    model = Toy()
    prompts = [[i] * i for i in range(9, 0, -1)]
    replay = trace.Replay(model, prompts, [[p[0] + 1] for p in prompts])
    assert replay.check() == (True, 9)
    calls = model.model.calls.copy()
    assert [ids for _, ids in calls] == [[1, 2, 3, 4], [5, 6, 7, 8], [9]]
    model.model.bad = 9
    assert replay.check() == (False, 9)
    assert replay.check() == (False, 1)
    model.model.bad = 5
    assert replay.check() == (False, 9)
    assert replay.check() == (False, 4)
    assert model.model.calls[-4:] == [calls[2], calls[0], calls[1], calls[1]]


def test_calibration_keeps_original_prefixes_and_scores_eos():
    model = Toy()
    answers = [[7, 8, 9], [9]]
    replay = trace.Replay(model, [[6], [0, 8]], answers)
    assert replay.check() == (True, 2)
    model.model.bad = 8
    assert replay.check() == (False, 2)
    assert replay.calibrate() == 2
    assert replay.check() == (True, 2)
    model.model.bad = 6
    assert replay.calibrate() == 1
    assert replay.check() == (True, 2)
    assert replay.calibrate() == 1
    model.model.bad = None
    assert replay.check() == (False, 2)
    assert answers == [[7, 8, 9], [9]]


def test_activity_excludes_padding_not_real_zeros_and_removes_hooks():
    model = Toy()
    replay = trace.Replay(model, [[0], [6]] + [[8]] * 3, [[1], [7, 8, 9]] + [[9]] * 3)
    rms = replay.activity()
    x = torch.tensor([0, 1, 6, 7, 8, 9] + [8, 9] * 3, dtype=torch.float32)
    expected = torch.stack([x, x + 1], 1).square().mean(0).sqrt()
    assert len(rms) == 3
    for proj in ("gate", "up", "down"):
        value = rms[f"model.mlp.{proj}_proj.weight"]
        assert value.device.type == "cpu" and value.dtype == torch.float32
        torch.testing.assert_close(value, expected[1:] if proj == "down" else expected)
    assert all(not m._forward_pre_hooks for m in model.modules())
    assert replay.check() == (True, 5)
