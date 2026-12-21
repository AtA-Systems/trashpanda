import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.s18b_prepare import BOS, EOS
from scripts.s18b_schema import SEEDS
from scripts.s18b_system import System
from scripts.s18x_eval import evaluate

pytestmark = pytest.mark.acceptance


def fixture():
    system = System('categorical', SEEDS[0], {'labels': list(range(12)), 'vocab': 32}, None)
    batch = {'codes': torch.tensor([[5, 6, 1, 0, 0]] * 2)}
    for side, count in [('p', 7), ('q', 1)]:
        batch[side + '_tokens'] = torch.tensor([[BOS, 8, EOS, 0]] * 2)
        batch[side + '_unit_ids'] = torch.zeros(2, 4, 8, dtype=torch.long)
        batch[side + '_starts'] = torch.zeros(2, 4, dtype=torch.long)
        fields = torch.zeros(2, count, 8, dtype=torch.long)
        fields[:, 0, 0] = 6 if side == 'q' else 2
        if side == 'p':
            fields[:, 1, 0] = 3
        batch[side + '_fields'] = fields
        batch[side + '_links'] = torch.where(fields.eq(0), 4, 1)
    return system, batch


class Reader(nn.Module):
    def __init__(self, batch):
        super().__init__()
        self.batch = batch

    def forward(self, tokens, query, hard=False):
        side = 'q' if query else 'p'
        ids = self.batch[side + '_fields'].clone()
        if query:
            ids[0, 0, 0] = 7
        elif not hard:
            ids[0] = ids[0].flip(0)
            ids[0, 0, 1] = 9  # erased by missing predicate
            ids[1, 1, 0] = 2  # duplicate, not a permutation
        return dict(fields=F.one_hot(ids, 12).float(),
                    links=F.one_hot(self.batch[side + '_links'], 6).float(),
                    starts=self.batch[side + '_starts'].float(),
                    units=F.one_hot(self.batch[side + '_unit_ids'], 12).float())


class Core(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.codec = codec
        self.calls = 0

    def forward(self, events):
        assert not torch.is_grad_enabled()
        self.calls += 1
        ids = self.codec.unpack_events(events)
        codes = torch.tensor([[5, 6, 1, 9, 9]] * len(ids))  # ignore suffix after EOS
        codes[:, 1] = ids[:, -1, 0]
        codes[ids[:, :-1, 0].sum(1) != 5] = 8  # missing EOS
        return F.one_hot(codes, 12).float()


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def decode(self, answer, bos, eos):
        self.seen.append(answer)
        return torch.tensor([[10, eos]] * len(answer.valid))


def test_interventions_and_shared_prediction():
    system, batch = fixture()
    system.parts['core'] = Core(system.codec)
    en, es = Decoder(), Decoder()
    system.parts.update({'dec_en': en, 'dec_es': es})
    out = evaluate(Reader(batch).eval(), system.eval(), batch, 'en')
    assert out['passage'].tolist() == [True, False]
    assert out['query'].tolist() == [False, True]
    assert not out['joint'].any() and not out['core'].any()
    assert out['gold_facts'].tolist() == [False, True]
    assert out['gold_query'].tolist() == [True, False]
    assert all(out[key].all() for key in ('gold_core', 'hard_passage', 'links', 'starts', 'units'))
    assert system.parts['core'].calls == 4
    assert len(en.seen) == len(es.seen) == 1 and en.seen[0] is es.seen[0]
    assert system.codec.unpack_answers(en.seen[0])[0].tolist() == [5, 7, 1, 0, 0]
    for name, tensor in out.items():
        if name in ('en', 'es'):
            assert tensor.shape == (2, 32) and tensor.dtype == torch.long
            assert tensor[0].tolist() == [10, EOS] + [0] * 30
            assert not tensor[1].any()
        else:
            assert tensor.shape == (2,) and tensor.dtype == torch.bool


def test_original_matches_system_read():
    system, batch = fixture()
    system.eval()
    out = evaluate(None, system, batch, 'es')
    expected = system.read(batch['p_tokens'], batch['q_tokens'], 'es')
    for lang, tokens in expected.items():
        assert torch.equal(out[lang], F.pad(tokens, (0, 32 - tokens.size(1))))
    assert torch.equal(out['passage'], out['hard_passage'])
