import io
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_edit_pilot as pilot


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(10, 4)
        self.layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            m = layer.mlp
            m.gate_proj = torch.nn.Linear(4, 8)
            m.up_proj = torch.nn.Linear(4, 8)
            m.down_proj = torch.nn.Linear(8, 4)
            self.layers.append(layer)

    def forward(self, inputs_embeds, use_cache):
        x = inputs_embeds
        for layer in self.layers:
            m = layer.mlp
            x = x + m.down_proj(torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))
        return SimpleNamespace(last_hidden_state=x)


class Tokenizer:
    eos_token_id = 4

    def apply_chat_template(self, *args, **kwargs):
        return [1, 2]

    def __call__(self, *args, **kwargs):
        return {"input_ids": [3, 5]}


def test_physical_writes():
    model = torch.nn.Module()
    model.model = Core()
    model.lm_head = torch.nn.Linear(4, 10)
    sel = {0: [0, 3], 1: [3, 5]}
    tok = Tokenizer()
    stock, refs = pilot.dense_reference(model, tok, ("q", "a"), sel)
    with pilot.DenseEdit(model, sel, base_id="toy", shape=(2, 4, 8)) as editor:
        before = editor.state_dict()
        base, _ = pilot.audit(model, before, before)
        assert stock == pilot.assistant_loss(model, tok, "q", "a", True)
        pilot.check_grad(editor, refs)
        editor.step(max_grad_norm=1.0)
        after = editor.state_dict()
        h, n = pilot.audit(model, before, after)
        assert h == base and min(n) > 0
        with pytest.raises(ValueError, match="write"):
            pilot.audit(model, before, before)
        model.lm_head.weight.detach().add_(1)
        assert pilot.audit(model, before, after)[0] != base


def test_parts():
    state = {
        "version": 1,
        "spec": (pilot.small.REV, pilot.SHAPE, pilot.LR, 0.01),
        "records": {},
    }
    for i, rows in pilot.selection().items():
        for n in pilot.NAMES:
            state["records"][i, n, tuple(rows)] = {
                "step": torch.tensor(2.0),
                **{k: torch.zeros(45, 896) for k in ("value", "exp_avg", "exp_avg_sq")},
            }

    def serialize(i):
        f = io.BytesIO()
        torch.save(pilot.pack(state, [2.0, 1.0], i), f)
        return f.getvalue()

    data = list(map(serialize, range(4)))
    restored, history = pilot.unpack(data)
    assert history == [2.0, 1.0] and pilot.fingerprint(restored) == pilot.fingerprint(
        state
    )
    with pytest.raises(ValueError, match="missing"):
        pilot.unpack(data[:3])
    with pytest.raises(ValueError, match="metadata"):
        pilot.unpack(data[::-1])
    next(iter(state["records"].values()))["step"].zero_()
    with pytest.raises(ValueError, match="optimizer"):
        pilot.unpack([serialize(0), *data[1:]])
