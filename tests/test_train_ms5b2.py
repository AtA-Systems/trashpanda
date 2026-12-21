import pytest
import torch

from scripts.train_ms5b2 import Fit, initial, inputs
from scripts.run_ms5a import MANIFEST, fingerprint


def test_paired_initialization_and_independent_steps():
    manifest = {'labels': list(range(118)), 'vocab': 768}
    def net(lang='en'):
        return initial(18001, lang, manifest)
    a, b = net(), net()
    assert fingerprint(a) == fingerprint(b) != fingerprint(net('es'))
    data = dict(passage_en=torch.full((2, 3, 10), 3), question_en=torch.full((2, 3, 8), 4),
                fields=torch.full((2, 3, 8, 8), 5))
    left, right = Fit(a, data, 'en'), Fit(b, data, 'en')
    left.tick(0)
    assert fingerprint(a) != fingerprint(b)
    right.tick(0)
    assert fingerprint(a) == fingerprint(b)
    assert left.check(1) == right.check(1)
    with pytest.raises(ValueError, match='step'):
        left.check(2)
    data['passage_en'][1, :, 4] = 8
    left.tick(1)
    data['passage_en'][1, :, 4] = 3
    right.tick(1)
    assert fingerprint(a) != fingerprint(b)


def test_no_answer_channel():
    with pytest.raises(ValueError, match='encoder training tensors'):
        inputs(dict(info=dict(manifest=MANIFEST), streams={'B': {'codes': None}, 'C': {}}), {}, 'cpu')
