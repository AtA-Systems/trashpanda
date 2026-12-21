import json

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.bench_s18z import dummy
from scripts.s18b2_model import Encoder
from scripts.s18z_graph import Fit, Reader, SHAPES, predict
from scripts.train_s18x import NAMES, objective

pytestmark = pytest.mark.acceptance


@pytest.fixture(autouse=True, scope='module')
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_small_reference_update_and_readout():
    batch = dummy(100, 'cpu', 2)
    named = {side + '_' + k: t for side, group in zip(('p', 'q'), batch)
             for k, t in zip(NAMES, group)}
    fit = Fit('S', 18101, .0003, 'cpu')
    ref = Encoder(False, 18101)
    exact(fit.model.state_dict(), ref.state_dict())
    opt = torch.optim.AdamW(ref.parameters(), lr=.0003 / 500, foreach=False)
    with sdpa_kernel(SDPBackend.MATH):
        loss = objective(ref, named)
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1., foreach=False)
    opt.step()
    fit.tick(batch)
    fit.join()
    metrics = fit.flush()
    assert json.loads(json.dumps(metrics, allow_nan=False)) == dict(
        loss=loss.item(), grad_norm=norm.item(), clip_frac=float(norm > 1))
    exact(fit.model.state_dict(), ref.state_dict())
    exact(fit.optim.state_dict(), opt.state_dict())
    reader = Reader(*SHAPES['S'], 0)
    reader.load_state_dict(fit.model.state_dict())
    for model in (ref, reader, fit.model):
        model.eval()
    with torch.no_grad():
        for query, (tokens, *_) in zip((False, True), batch):
            outputs = []
            hook = ref.direct.register_forward_hook(lambda m, args, out: outputs.append(out))
            for hard in (False, True):
                exact(reader(tokens, query, hard), ref(tokens, query, hard))
            hook.remove()
            exact(predict(fit.model, tokens, query), outputs[0].unflatten(1, (-1, 8)))


def test_resume_and_window():
    fit = Fit('S', 18102, .0006, 'cpu')
    batch = dummy(12, 'cpu', 2)
    fit.tick(batch)
    with pytest.raises(ValueError, match='flush'):
        fit.state()
    fit.flush()
    fit.halve()
    saved = fit.state()
    other = Fit.restore(saved, 'cpu')
    separate = []
    for i in (2, 3):
        batch = dummy(i, 'cpu', 2)
        fit.tick(batch)
        other.tick(batch)
        separate.append(other.flush())
        assert other.optim.param_groups[0]['lr'] == .0003 * (i / 500)
    assert fit.flush() == {k: (v + separate[1][k]) / 2 for k, v in separate[0].items()}
    a, b = fit.state(), other.state()
    assert a.pop('shape') == b.pop('shape') == 'S'
    exact(a, b)
    assert saved['step'] == 1 and saved['halvings'] == 1
    assert saved['optim']['state'][0]['step'].item() == 1
    assert not torch.equal(saved['model']['token.weight'], fit.model.token.weight)


def test_warmup_boundary_and_immediate_halving():
    fit = Fit('S', 18002, .0003, 'cpu')
    batch = dummy(13, 'cpu', 1)
    fit.tick(batch)
    fit.flush()
    # Advance the cursors together rather than doing 497 unrelated updates.
    fit.step = 498
    for state in fit.optim.state.values():
        state['step'].fill_(fit.step)
    for expected in (.0003 * (499 / 500), .0003, .0003):
        fit.tick(batch)
        assert fit.optim.param_groups[0]['lr'] == expected
    fit.halve()
    fit.tick(batch)
    assert fit.optim.param_groups[0]['lr'] == .00015
    fit.flush()


@pytest.mark.parametrize('shape', ['W', 'D'])
def test_wide_reader(shape):
    model = Reader(*SHAPES[shape], 1)
    tokens = dummy(12, 'cpu', 1)[1][0]
    with torch.no_grad():
        logits = predict(model, tokens, True)
        assert logits.shape == (1, 1, 8, 118)
        exact(logits.softmax(-1), model(tokens, True)['fields'])


@pytest.mark.parametrize('bad', ['parameter', 'moment', 'metric'])
def test_nonfinite(bad):
    fit = Fit('S', 18001, .0003, 'cpu')
    fit.tick(dummy(1, 'cpu', 1))
    param = next(fit.model.parameters())
    tensor = {'parameter': param.detach(), 'moment': fit.optim.state[param]['exp_avg_sq'],
              'metric': fit._metrics}[bad]
    tensor.flatten()[0] = float('nan')
    with pytest.raises(FloatingPointError):
        fit.flush()
