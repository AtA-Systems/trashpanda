from pathlib import Path
import pytest

torch = pytest.importorskip('torch')


def test_oracle_slots_no_query_room(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import s17d_model as m
    import s17d_data as d
    rows = d.panels()['val']['common'][0]
    labels = m.fields(rows)
    wire = m.input_wire(labels).checked(32,256)
    assert m.rule(wire).tolist() == [d.answer(r) for r in rows]
    assert not wire.values[:,3,136:].any() and not wire.valid[:,4:].any()
    labels[:,3,2] = 5
    assert torch.equal(wire.values,m.input_wire(labels).values)
    core = m.make('core',0,'cpu')
    torch.testing.assert_close(core(wire),core(m.input_wire(labels[:,[2,0,1,3]])))
    assert m.answer_wire(torch.arange(10)).checked(32,256).valid.sum()==10


def test_independent_objectives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import s17d_model as m
    from s17d_prepare import encode, data
    batch = encode(data.batch(0))
    for k in m.MODULES:
        need = ['fields','codes'] if k=='core' else [k, 'fields' if k.startswith('enc') else 'codes']
        model = m.make(k,42,'cpu')
        loss = m.objective(k,model,{n:batch[n] for n in need})
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
