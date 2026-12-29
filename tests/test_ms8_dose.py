import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_dose as dose
from scripts import ms8_large, ms8_recycle
from scripts import ms8_specialize as old

pytestmark = pytest.mark.unit


def test_pins_and_plans(tmp_path):
    root = Path(__file__).resolve().parents[1] / "reports/cognition"
    for arm in dose.ARMS:
        spec = dose.plan(arm)
        parent = "target" if arm == "copied" else arm
        published = json.loads((root / f"COG-EXP-032-{parent}.json").read_text())
        assert old.plan(parent) == published["plan"]
        bundle = published["phases"]["train"]["bundles"][-1]
        assert bundle["step"] == 64 and bundle["sha256"] == spec["parent_sha"]
        assert spec["parent_arm"] == parent and spec["steps"] == 512
        with pytest.raises(ValueError, match="identity"):
            dose.fit(tmp_path, spec, "missing", "unpinned")
    with pytest.raises(ValueError):
        dose.plan("ablate")


def test_copy_selected_nf4_only(monkeypatch):
    base = SimpleNamespace()
    module = SimpleNamespace(base=base, indices=torch.tensor([1, 3]))
    originals = []
    for i, name in enumerate(("gate", "up", "down")):
        shape = (3, 4) if name == "down" else (4, 3)
        dense = torch.arange(12, dtype=torch.float16).reshape(shape) + 20 * i
        packed = torch.full((6, 1), i, dtype=torch.uint8)
        packed.quant_state = SimpleNamespace(quant_type="nf4", dense=dense)
        originals.append((packed.clone(), dense.clone()))
        proj = SimpleNamespace(
            weight=packed, in_features=shape[1], out_features=shape[0]
        )
        setattr(base, name + "_proj", proj)
        setattr(
            module, name, torch.nn.Parameter(torch.zeros((3, 2) if i == 2 else (2, 3)))
        )

    def unpack(weight, quant):
        assert torch.equal(weight, originals[int(weight[0, 0])][0])
        return quant.dense

    bnb = SimpleNamespace(functional=SimpleNamespace(dequantize_4bit=unpack))
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)
    dose._copy_nf4(module)
    for name, (packed, dense) in zip(("gate", "up", "down"), originals):
        weight = getattr(base, name + "_proj").weight
        assert torch.equal(weight, packed) and torch.equal(
            weight.quant_state.dense, dense
        )
        expected = dense[:, [1, 3]] if name == "down" else dense[[1, 3]]
        torch.testing.assert_close(getattr(module, name), expected.float())
    base.gate_proj.weight.quant_state.quant_type = "fp4"
    with pytest.raises(ValueError, match="NF4"):
        dose._copy_nf4(module)


@pytest.fixture
def cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic)


class Projection(torch.nn.Module):
    def __init__(self, width, height):
        super().__init__()
        self.in_features, self.out_features = width, height
        self.register_buffer("weight", torch.ones(1, dtype=torch.float16))

    def forward(self, x):
        return self.weight.expand(len(x), self.out_features)


@pytest.mark.parametrize("arm", dose.ARMS)
def test_fit_cpu(tmp_path, monkeypatch, cpu, arm):
    # Keep the real Intervention, parameter layout, optimizer, and checkpoint I/O.
    base = torch.nn.Module()
    base.gate_proj = Projection(5120, 13824)
    base.up_proj = Projection(5120, 13824)
    base.down_proj = Projection(13824, 5120)
    model = torch.nn.Module()
    model.model = SimpleNamespace(layers=[SimpleNamespace(mlp=base)] * 48, norm=None)
    model.lm_head = None
    monkeypatch.setattr(ms8_large, "load", lambda _: (model, None))
    parent_arm = dose.plan(arm)["parent_arm"]
    idx = None if arm == "lora" else list(range(37))
    module = ms8_recycle.Intervention(base, parent_arm, idx)
    opt = torch.optim.AdamW(module.parameters(), lr=0.0005, foreach=False)
    for p in module.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    for moment in opt.state.values():
        moment["step"].fill_(64)
    state = {
        "plan": old.plan(parent_arm),
        "indices": idx,
        "step": 64,
        "loss": [9.0] * 64,
        "train": module.train_state(),
        "optimizer": opt.state_dict(),
    }
    parent = tmp_path / "parent.pt"
    parent.write_bytes(old.encode(state))
    pin = old.digest(parent.read_bytes())
    monkeypatch.setitem(dose.PINS, parent_arm, pin)
    spec = dose.plan(arm)
    extracted, updates, copies = [], [], []

    def features(model, tok, question, answer):
        extracted.append(question)
        x = torch.ones(1, 1, dtype=torch.float16)
        return (x, x), torch.tensor([(len(extracted) - 1) % 97])

    def loss(which, x, norm, head, y, backward=False):
        if which is base:
            return torch.tensor(2.0)
        if backward:
            updates.append(y.item())
            for p in which.parameters():
                p.grad = torch.full_like(p, 0.001 * (1 + y.item()))
        return next(which.parameters()).detach().flatten()[0].abs() + 1

    def copy(which):
        copies.append(which.indices.tolist())
        for p in which.parameters():
            p.detach().fill_(3)

    monkeypatch.setattr(old, "features", features)
    monkeypatch.setattr(ms8_recycle, "loss", loss)
    monkeypatch.setattr(dose, "_copy_nf4", copy)
    receipts = []

    def run(directory, end, resume=None):
        dose.fit(
            directory,
            spec,
            parent,
            pin,
            receipts.append,
            end,
            resume and resume["path"],
            resume and resume["sha256"],
        )
        receipt = receipts[-1]
        assert receipt["bytes"] < old.LIMIT
        return dose.restore(receipt["path"], receipt["sha256"], spec)

    saved = run(tmp_path, 128)
    assert len(extracted) == len(set(extracted)) == 97
    assert saved["indices"] == idx
    if arm == "copied":
        assert copies == [idx] and updates == old.order() + old.order(43)
        assert saved["loss"][0] == 4.0
        assert [r["step"] for r in receipts] == [64, 128]
    else:
        assert not copies and updates == old.order(43)
        assert saved["loss"][:64] == state["loss"]
        assert saved["loss"][64] == loss(module, None, None, None, None).item()
        assert [r["step"] for r in receipts] == [128]
        assert saved["optimizer"]["state"][0]["exp_avg"].max() > 0.0001
    assert set(saved["diagnostics"]) == {"stock", "initial", 64, 128}
    if arm == "target":
        audit = receipts[-1]
        resumed = run(tmp_path, 512, audit)
        assert [r["step"] for r in receipts] == list(range(128, 513, 64))
        assert set(resumed["diagnostics"]) == {"stock", "initial", 64, 128, 256, 512}
        assert updates == [i for epoch in range(1, 8) for i in old.order(42 + epoch)]
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        uninterrupted = run(fresh, 512)
        for key in ("plan", "indices", "step", "loss", "diagnostics"):
            assert uninterrupted[key] == resumed[key]
        for key in ("train", "optimizer"):
            torch.testing.assert_close(uninterrupted[key], resumed[key], rtol=0, atol=0)
        with pytest.raises(ValueError, match="digest"):
            dose.restore(audit["path"], "bad", spec)
        saved["diagnostics"][128]["validation"][0] = float("nan")
        bad = old.encode(saved)
        path = tmp_path / "bad.pt"
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="diagnostic"):
            dose.restore(path, old.digest(bad), spec)
