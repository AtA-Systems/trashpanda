"""Offline runner contracts. No downloads, GPU, private data or network."""

import math
import struct
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import train_ms6_s2 as s

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def stream(tmp_path):
    binary = tmp_path / "train.bin"
    ends = tmp_path / "train.ends"
    raw = ("Prueba año café. Some sample words. " * 600).encode()[: s.cp.UPDATE]
    binary.write_bytes(raw)
    ends.write_bytes(struct.pack("<6q", 1, 33, 504, 512, 1300, len(raw)))
    return s.Stream((binary, ends), 1)


def test_writer_resets(tmp_path):
    data = stream(tmp_path)
    x, y, pos = data.batch(0)
    assert x.shape == (32, 512) and torch.equal(y.flatten(), data.data.long())
    assert (x[0] == 256).nonzero().flatten().tolist() == [0, 1, 33, 504]
    assert pos[0, 33] == 0 and pos[0, 32] == 31 and pos[1, 0] == 0
    assert x[0, 34] == y[0, 33] and x[2, 276] == 256
    m = s.layout(pos[:1], True)[0, 0]
    assert m[0, 0] and not m[1, 0] and not m[2, 3] and m[3, 2]
    with pytest.raises(ValueError):
        data.batch(1)


def test_layout_uses_position_resets_not_position_equality():
    pos = torch.tensor([[0, 0, 1, 2, 0, 1], [0, 1, 2, 0, 1, 2]])
    docs = (pos == 0).cumsum(-1)
    expected = docs[:, :, None] == docs[:, None, :]
    assert torch.equal(s.layout(pos, False)[:, 0], expected)
    assert torch.equal(s.layout(pos, True)[:, 0], expected.tril())


def test_reader_masks(tmp_path):
    data = stream(tmp_path)
    x, y, pos = data.batch(0, 88)
    assert torch.equal(x, data.batch(0, 88)[0]) and not torch.equal(
        x, data.batch(0, 89)[0]
    )
    assert ((x == 257).sum(1) == 77).all() and torch.equal(x == 257, y != -100)
    assert torch.equal(torch.where(x == 257, y, x).flatten(), data.data.long())
    for row in range(32):
        for block in (x[row] == 257).nonzero().view(7, 11):
            assert (pos[row, block].diff() == 1).all()
    m = s.layout(pos[:1], False)[0, 0]
    assert not m[1, 0] and m[2, 3] and m[3, 2]
    assert s.seed("train", "en", "reader", 11, 0) != s.seed(
        "train", "en", "reader", 11, 610
    )
    assert s.seed("init", "reader", "en", 11) != s.seed("init", "writer", "en", 11)


def test_packed_model_isolation():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(23)
        model = s.Backbone("reader")
        assert sum(p.numel() for p in model.parameters()) == s.PARAMS
        assert "cos" not in model.state_dict() and not torch.equal(
            model.cos[0], model.cos[256]
        )
        x = torch.arange(512)[None, :] % 256
        pos = torch.arange(512)[None, :] % 256
        first = model(x, pos)
        x[:, :256] = 17
        assert torch.equal(first[:, 256:], model(x, pos)[:, 256:])
        model.causal = True
        first = model(x, pos)
        x[:, 400:] = 18
        assert torch.equal(first[:, :400], model(x, pos)[:, :400])


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(258))

    def forward(self, x, pos):
        return self.bias.expand(*x.shape, 258)


def test_validation(tmp_path):
    data = stream(tmp_path)
    masks = s.word_masks(data, "es")
    model = Toy()
    assert not torch.any(masks[0] & masks[1])
    for groups, n in [(None, 512), (masks, 77)]:
        metrics = s.validate(model, data, "es", groups, lambda: None, "cpu")
        assert metrics["primary"]["bytes"] == 32 * n
        for result in metrics.values():
            assert result["bytes"] > 0 and result["bits_per_byte"] == pytest.approx(
                math.log2(258)
            )
    with torch.no_grad():
        model.bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        s.validate(model, data, "es", None, lambda: None, "cpu")


def test_accumulation_and_warmup(tmp_path):
    data = stream(tmp_path)
    model = Toy()
    opt = torch.optim.SGD(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, s.warmup)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-6)
    assert s.warmup(99) == s.warmup(609) == s.warmup(6099) == 1
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss = s.train_update(model, opt, scheduler, scaler, data.batch(0), device="cpu")
    assert scheduler.last_epoch == 1 and loss == pytest.approx(math.log(258))
    expected = (
        torch.bincount(data.data.long(), minlength=258) / len(data.data) - 1 / 258
    )
    torch.testing.assert_close(
        model.bias.detach(), 3e-6 * expected, rtol=1e-4, atol=1e-11
    )


def test_guardrails_before_cuda():
    args = SimpleNamespace(
        role="reader",
        language="en",
        seed=11,
        arm="repeat",
        target=6100,
        seconds=42,
        resume=None,
    )
    with pytest.raises(ValueError, match="verified resume"):
        s.execute(args)
    args.resume = ["invalid", 500, "0" * 64]
    with pytest.raises(ValueError, match="tier"):
        s.execute(args)
    args.arm = "fresh"
    args.target = 610
    args.seconds = 5401
    args.resume = None
    with pytest.raises(ValueError, match="allowance"):
        s.execute(args)
