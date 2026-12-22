import pytest
import torch
from torch import nn

from scripts.run_ms5b1 import PRIMARY, REGRESSION, Segmented, combine, decision, split


def test_period_grammar():
    assert split(' A.  B. ') == ['A.', 'B.']
    for invalid in ('', 'A', 'A..B.', 'A. B'):
        with pytest.raises(ValueError):
            split(invalid)


def test_concat_preserves_duplicates_order_and_rejects_overflow():
    logits = torch.zeros(5, 7, 8, 5)
    logits[0, [1, 4], 0, 3] = 2
    logits[0, 2, 0, 1] = 5  # EOS is not a predicate
    logits[1, 0, 0, 2] = 3
    logits[2:, :, 0, 4] = 1
    out, overflow = combine(logits, [2, 1, 2])
    assert overflow == [False, False, True]
    assert out[:, :, 0].argmax(-1).tolist() == [[3, 3, 2, 0, 0, 0, 0], [4]*7, [0]*7]
    wrapper = Segmented(FakeEncoder())
    q = torch.tensor([5])
    assert wrapper((logits, [2, 1, 2]), False).equal(out)
    assert wrapper(q, True) is q and wrapper.overflow == overflow


class FakeEncoder(nn.Module):
    def forward(self, tokens, question):
        return tokens


def test_no_averaging_away_a_failed_cell():
    cells = {f: {'joint': [0, 52], 'path': [0, 52]} for f in PRIMARY}
    cells['context'] = {}
    for f in REGRESSION:
        cells[f] = {k: [128, 122] for k in ('joint', 'en', 'es', 'both')}
    assert all(decision(cells).values())
    cells['mixed']['path'][1] = 51
    cells['day']['es'][1] = 121
    assert not any(decision(cells).values())
