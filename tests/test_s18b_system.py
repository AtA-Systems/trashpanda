import pytest
import torch
from scripts.s18b_system import ARMS, SEEDS, System, count, field_loss
from scripts.s18b_prepare import prepare
from scripts.s18b_noise import fit_noise, fold

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def fixture():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        p = prepare(8)
        yield (lambda arm:System(arm, SEEDS[0], p['manifest'], p['vectors']),
               {k:x[0].long() for k,x in p['train'].items()}, p)
    finally:
        torch.set_num_threads(threads)


def test_gradient_isolation_and_swap(fixture):
    make, batch, _ = fixture
    model = make('hybrid')
    for name, loss in model.losses(batch, 0).items():
        model.zero_grad(set_to_none=True)
        loss.backward()
        for key, net in model.parts.items():
            assert all((p.grad is not None) == (key == name) for p in net.parameters())
    calls = []
    def note(part, args, output):
        calls.append((part, id(args[0])))
    for k in ['core','dec_en','dec_es']:
        model.parts[k].register_forward_hook(note)
    out = model.eval().read(batch['passage_en'][:2], batch['question_en'][:2], 'en')
    assert set(out) == {'en','es'}
    assert sum(net is model.parts['core'] for net,_ in calls) == 1
    assert len({wire for net,wire in calls if net is not model.parts['core']}) == 1


def test_arm_contract(fixture):
    make, batch, _ = fixture
    ref = make('categorical')
    assert count(ref) == count(make('hybrid'))
    assert abs(count(make('text')) / count(ref) - 1) <= .05
    for arm in ARMS:
        model = make(arm)
        if arm in ('hybrid', 'equality', 'no_sense'):
            state = model.parts.state_dict()
            assert all(torch.equal(v, state[k]) for k,v in ref.parts.state_dict().items())
        assert all(torch.isfinite(x) for x in model.losses(batch, 0).values())


def test_calibrated_clean_equivalence(fixture):
    make, batch, p = fixture
    groups = p['groups']
    train = {k:{g for g in groups if fold(g) != k} for k in range(3)}
    from scripts.s18b_system import calibrated_events
    clean = p['train']['fields'].flatten(0,1).long()
    noise = fit_noise(clean, clean, groups, train, len(p['labels']))
    events = calibrated_events(clean, dict(en=noise, es=noise), 91)
    assert torch.equal(events, clean)
    model = make('categorical')
    base = model.losses(batch,0)
    with pytest.raises(ValueError):
        calibrated_events(clean, dict(en=noise, es=noise, answers=noise), 91)
    blank = {'counts': torch.zeros_like(noise['counts'])}
    bad = calibrated_events(clean, dict(en=blank, es=noise), 91)
    assert (bad != clean).flatten(1).any(1).sum() == len(clean)//8
    changed = model.losses(batch,0,events=bad[:16])
    assert base['core'] != changed['core']
    for name in ('dec_en', 'dec_es', 'enc_en', 'enc_es'):
        assert torch.equal(base[name], changed[name])


def test_sense_ablation_retains_other_targets():
    fields = torch.tensor([[[2,3,0,0,0,0,4,5],[3,2,0,0,0,0,4,5]]])
    logits = torch.zeros((1,2,8,6), requires_grad=True)
    field_loss(logits, fields, omit_sense=2).backward()
    assert not logits.grad[0,0,-1].any()
    assert logits.grad[0,0,0].any() and logits.grad[0,1,-1].any()


def test_swap_changes_only_bindings(fixture):
    from scripts.s18b_system import swap_bindings
    make, batch, p = fixture
    give = p['labels'].index('give')
    fields = batch['fields']
    changed = swap_bindings(fields, give)
    assert not torch.equal(changed, fields)
    assert torch.equal(changed[:, 7], fields[:, 7])
    assert torch.equal(fields, swap_bindings(changed, give))
    model = make('categorical').eval()
    sample = model.diagnose(batch['passage_es'], batch['question_es'], 'es', swap=True)
    assert len(sample['rule']) == 16
    assert sample['codes'].shape == (16,5)
