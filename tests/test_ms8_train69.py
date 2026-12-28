"""Exercise the actual trainer, editor, physical audit and recovery on CPU."""

import hashlib

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_train66 as t


@pytest.fixture
def projections():
    nn = torch.nn
    root = nn.Module()
    root.model = nn.Module()
    root.model.layers = nn.ModuleList()
    for i in range(24):
        layer = nn.Module()
        layer.mlp = nn.Module()
        for j, name in enumerate(("gate_proj", "up_proj", "down_proj")):
            proj = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                proj.weight.copy_(
                    torch.arange(1, 5).view(2, 2) / 128 + (3 * i + j) / 256
                )
            setattr(layer.mlp, name, proj)
        root.model.layers.append(layer)
    return root


def test_stock_mismatch_rejected_before_mutation(projections):
    ids = torch.arange(72) * 4
    p = t.Pruner(projections)
    original = p.zero(ids)
    p.restore(ids, original)
    digest = hashlib.sha256(original.flip(0).numpy().tobytes()).hexdigest()
    with pytest.raises(ValueError, match="stock selection mismatch"):
        t.scalar.ScalarEdit(projections, ids, base_id="cpu", stock_sha256=digest)
    with pytest.raises(ValueError, match="already be zero"):
        t.scalar.ScalarEdit(projections, ids, base_id="cpu")
    assert all(w.requires_grad for w in projections.parameters())
    assert all(not m._forward_hooks for m in projections.modules())


@pytest.mark.parametrize("arm", ["b", "c", "d"])
def test_training_initialization_and_archive(arm, projections, tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    ids = torch.arange(72) * 4 + (0 if arm == "c" else 1)
    p = t.Pruner(projections)
    original = p.zero(ids)
    pristine = p.audit(ids, original)
    p.restore(ids, original)
    spec = {
        **t.plan(arm),
        "selection": t.base.editor_spec(ids)[1],
        "original_sha256": t.sha(original.numpy().tobytes()),
    }
    for module in (t, t.base):
        for key, value in [
            ("BASE", pristine),
            ("SIZE", 72),
            ("MATRIX", 4),
            ("BOUNDARIES", (1, 2)),
        ]:
            monkeypatch.setattr(module, key, value)
    monkeypatch.setattr(t, "plan", lambda _arm: spec)
    monkeypatch.setattr(t, "mask", lambda *_: ids)
    monkeypatch.setattr(t, "pairs", lambda: [("x", "y"), ("a", "b")])
    monkeypatch.setattr(t.old.small, "load", lambda *_: (projections, None))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1)
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(transformers, "__version__", "4.57.6")
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *_: None)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    initial = []

    def loss(model, *_, backward=False):
        selected = torch.stack(
            [
                w.view(-1)[int(k % 4)]
                for w, k in zip(model.parameters(), ids, strict=True)
            ]
        ).detach()
        initial.append(selected)
        value = sum(
            m(torch.ones(1, 2)).sum()
            for m in model.modules()
            if isinstance(m, torch.nn.Linear)
        )
        if backward:
            value.backward()
        return 0.30685240030288696 if torch.equal(original, selected) else 0.5

    monkeypatch.setattr(t, "assistant_loss", loss)
    try:
        with torch.random.fork_rng(devices=[]):
            result = t.run(tmp_path, lambda f: f.read_bytes(), arm)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert torch.equal(initial[0], original)
    target = original if arm != "b" else torch.zeros_like(original)
    assert all(torch.equal(v, target) for v in initial[1:4])
    assert torch.all(initial[4] != target)
    assert len(result["records"]) == 2
    assert result["records"]["2"]["base"] == pristine
    assert len(list(tmp_path.glob("*/*.pt"))) == 8
    assert all(not m._forward_hooks for m in projections.modules())
