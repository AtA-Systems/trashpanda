from scripts.ms5c_preflight import LANGS, NAMES, SEEDS, STATUS, measure, passes


def test_boundary_requires_every_decoder_and_both_controls():
    starts = {str(s): dict(decoded={l: [*NAMES, *(v[i] for v in STATUS.values())]
                                   for i, l in enumerate(LANGS)},
                           inputs={l: {k: dict(pairs=52) for k in ('joint', 'lookup')} for l in LANGS})
              for s in SEEDS}
    assert passes(starts)
    last = starts[str(SEEDS[-1])]
    last['inputs']['es']['joint']['pairs'] = 51
    assert not passes(starts)
    last['inputs']['es']['joint']['pairs'] = 52
    last['decoded']['en'][-1] = STATUS['missing'][0]
    assert not passes(starts)


def test_lookup_cannot_substitute_for_preserving_premises():
    labels = ['', '<end>', 'older', 'Alba', 'Diana', '+']
    a = [2, 3, 0, 0, 4, 0, 5, 0]
    b = [2, 4, 0, 0, 3, 0, 5, 0]
    q = [2, 3, 0, 0, 4, 0, 0, 0]
    def event(x):
        return tuple(labels[i] for i in x)
    row = dict(facts=(event(a), event(b)), query=event(q), answer=(STATUS['conflict'][0],))
    grids = [[b, a, *([[0]*8]*5), q] for _ in range(128)]
    grids[1][2] = a
    outcome = measure([row]*128, grids, labels)
    assert outcome['joint'] == dict(pairs=63, conflict=64, consistent=63)
    assert outcome['lookup']['pairs'] == 64


def test_published_boundary():
    import json
    from pathlib import Path
    from scripts.ms5c_preflight import PARENT, PARENT_SHA, checked, digest, probe_rows

    root = Path(__file__).resolve().parents[1]
    result = json.loads((root/'reports/cognition/ms5c-preflight.json').read_bytes())
    checked(root/PARENT, PARENT_SHA)
    assert result['parent'] == PARENT_SHA
    assert result['panel'] == digest(json.dumps(probe_rows(), sort_keys=True).encode())
    assert passes(result['starts']) == result['passed'] is True
    for start in result['starts'].values():
        for lang in LANGS:
            for metric in ('joint', 'lookup'):
                assert start['inputs'][lang][metric] == dict(pairs=64, conflict=64, consistent=64)
