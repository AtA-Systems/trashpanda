import pytest
import torch

from scripts.s18b_control import Shortcut, make_control

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module', autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.manual_seed(18)
        yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize('vocab,concepts,target', [(73, 27, 800_000), (1024, 191, 2_000_000)])
def test_capacity(vocab, concepts, target):
    model = make_control(vocab, concepts, target)
    assert abs(sum(p.numel() for p in model.parameters()) - target) <= target * .05


def test_impossible():
    with pytest.raises(ValueError, match='5%'):
        make_control(51, 12, 1)


def test_independence_causality_and_gradients():
    model = make_control(51, 12, 1_200_000)
    p, q = torch.randint(1, 51, (2, 2, 160))
    prefix = torch.randint(1, 51, (2, 32))
    lang = torch.tensor([0, 1])
    logits, fields = model(p, q, prefix, lang)
    assert logits.shape == (2, 32, 51)
    assert fields.shape == (2, 8, 8, 12)
    (logits.square().mean() + fields.square().mean()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    with torch.no_grad():
        a, fa = model(p.flip(0), q, prefix, lang)
        b, fb = model(p, q.flip(0), prefix, lang)
        c, fc = model(p, q, prefix, 1 - lang)
        for changed in (a, b, c):
            assert not torch.allclose(logits, changed)
        torch.testing.assert_close(fa[:, 7], fields[:, 7])
        torch.testing.assert_close(fb[:, :7], fields[:, :7])
        torch.testing.assert_close(fc, fields)
        assert not torch.allclose(fa[:, :7], fields[:, :7])
        assert not torch.allclose(fb[:, 7], fields[:, 7])
        changed = prefix.clone()
        changed[:, 8:] = 0
        d, fd = model(p, q, changed, lang)
        torch.testing.assert_close(d[:, :8], logits[:, :8])
        torch.testing.assert_close(fd, fields)


@torch.no_grad()
def test_padding_and_greedy_termination(monkeypatch):
    model = make_control(51, 12, 900_000).eval()
    p = torch.tensor([[2, 3], [0, 0]])
    q = torch.tensor([[4], [5]])
    lang = torch.tensor([0, 1])
    prefix = torch.ones_like(q)
    pad = lambda x: torch.nn.functional.pad(x, (0, 3))
    torch.testing.assert_close(model(p, q, prefix, lang), model(pad(p), pad(q), prefix, lang))

    def scripted(sources, prefix, output_language):
        assert prefix[:, 0].tolist() == [1, 1]
        tokens = torch.tensor([2, 2 if prefix.size(1) == 3 else 4])
        return torch.nn.functional.one_hot(tokens, 51)[:, None].float()

    monkeypatch.setattr(model, '_generate', scripted)
    assert model.decode(p, q, lang, 1, 2, 2).tolist() == [[2, 0], [4, 4]]
    assert model.decode(p, q, lang, 1, 2).tolist() == [[2, 0, 0], [4, 4, 2]]


@pytest.mark.parametrize('mode', ['question', 'bag', 'position'])
def test_restricted_inputs(mode):
    model = Shortcut(51, 12, mode)
    p = torch.tensor([[1, 3, 1, 0], [3, 1, 1, 0]])
    q = torch.tensor([[4, 5, 0], [4, 5, 0]])
    out = model(p, q)
    assert out.shape == (2, 5, 12)
    # Compare identical batch positions: CPU kernels can round rows differently.
    # Swapping the two passage orders must still preserve every logit exactly.
    assert torch.equal(out, model(p.flip(0), q))
    torch.testing.assert_close(out, model(p[:, :-1], q[:, :-1]))
    changed = model(p * 2, q)
    assert torch.equal(out, changed) == (mode != 'bag')
    assert torch.equal(out, model(p, q * 2)) == (mode == 'position')
    assert torch.equal(out, model(p * 0, q)) == (mode == 'question')
