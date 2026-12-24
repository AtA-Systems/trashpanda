from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from scripts import ms7_prepare as prepare
from scripts.train_ms7 import Data
from trashpanda.cognition.wiki_policy import CorePolicy


class Capture(torch.nn.Module):
    def forward(self, ids, types, x):
        self.args = ids, types, x
        logits = torch.zeros(1, ids.size(1) + 1)
        logits[0, -1] = 1
        return logits


@pytest.mark.parametrize("local", [True, False])
def test_prepared_batch_parity(tmp_path, local):
    tok = Tokenizer(models.WordLevel({"?": 1, "1990": 2, "É": 3}, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    question = "É born 1990?"
    candidates = [(SimpleNamespace(title="É", text="born 1990 in X"), 2.0)]
    if not local:
        candidates.append((SimpleNamespace(title="A_B", text="1990"), 4.0))
    model = Capture()
    assert CorePolicy(model, tok)(question, candidates, local) == len(candidates)
    q = np.zeros((1, 42), np.int32)
    docs = np.zeros((2, 214), np.int32)
    refs = np.zeros((1, 4, 5), np.int32)
    x = np.zeros((1, 4, 5, 16), np.float32)
    tokens = [101, *prepare.encode(tok, question), 102]
    q[0, : len(tokens)] = tokens
    v = 0 if local else 2
    for i, (p, score) in enumerate(candidates):
        tokens = [*prepare.encode(tok, p.title), 102, *prepare.encode(tok, p.text), 102]
        docs[i, : len(tokens)] = tokens
        refs[0, v, i] = i
        x[0, v, i] = prepare.features(
            prepare.words(question),
            prepare.words(p.title),
            prepare.words(p.text),
            None if local else 1 - i,
            score,
            4.0,
        )
    path = tmp_path / "toy.npz"
    np.savez(path, q=q, docs=docs, refs=refs, x=x, y=np.zeros((1, 4), np.int64))
    expected, _ = Data(path, "cpu").batch([0], v, len(candidates), 256)
    for actual, reference in zip(model.args, expected, strict=True):
        assert actual.size(1) == (1 if local else 5)
        torch.testing.assert_close(
            actual[:, : len(candidates)], reference, rtol=0, atol=0
        )
        assert not actual[:, len(candidates) :].any()


def test_empty_and_limits():
    policy = CorePolicy(Capture(), Tokenizer(models.WordLevel({"x": 1}, unk_token="x")))
    assert policy("x", [], False) == 0
    with pytest.raises(ValueError):
        policy("x", [(None, 1.0)] * 6, False)
