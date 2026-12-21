"""Invented fixtures only: no study input or held-out data."""
from pathlib import Path

import pytest
import torch


@pytest.mark.unit
def test_early_close_matrix(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16_final as f

    def weights(value):
        return {'weight': torch.tensor([[float(value)]])}

    def make_core(*args):
        return torch.nn.Linear(1, 1, bias=False), None

    monkeypatch.setattr(f, 'make_core', make_core)
    monkeypatch.setattr(f.data, 'panels', lambda: ({'v': [1]}, {'t': [2]}, None))
    monkeypatch.setattr(f.data, 'encode', lambda rows: torch.tensor(list(rows)))
    monkeypatch.setattr(f.scoring, 'prepare', lambda *args: (None, None))
    monkeypatch.setattr(f.scoring, 'cache', lambda a, b, panel, device: panel)
    monkeypatch.setattr(f.scoring, 'evaluate', lambda core, panel, parts: [core.weight.item(), panel['t'][0]])
    seeds = {}
    ctx = dict(seeds=seeds, validation_hash=f.data.digest(torch.tensor([1])), data_seed=f.data.SEED,
               micro=16, match=f.MATCH, flops=f.FLOPS)
    checkpoint = {'meta': dict(last={'step': 3000}, context=ctx), 'history': [{'step': 3000}]}
    parents = {p: {'core': weights(p)} for p in f.PARENTS}
    for p in parents:
        for width in f.FLOPS:
            key = f'{p}-{width}'
            seeds[key] = p + width
            state = checkpoint[key] = dict(core=weights(width), key=key, seed=p + width, micro=16)
            if width >= 512:
                checkpoint[key + '-match'] = weights(-width)
            elif width != 64:
                state['matched'] = weights(-width)
    dest = tmp_path / 'scores'
    scores = f.evaluate_paused(parents, checkpoint.__getitem__, {}, dest)['evaluation']
    assert len(scores) == len(list(dest.glob('*.json'))) == 30
    for p in parents:
        assert scores[f'{p}-256-installed'] == [p, 2]
        for width in f.FLOPS:
            assert scores[f'{p}-{width}-terminal'] == [width, 2]
            if width != 64:
                assert scores[f'{p}-{width}-matched'] == [-width, 2]
    with pytest.raises(FileExistsError):
        f.evaluate_paused(parents, checkpoint.__getitem__, {}, dest)
