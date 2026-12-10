import pytest
import torch

from trashpanda.cognition.config import Config
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Anchor, TextDecoder, TextEncoder, Tokenizer
from trashpanda.cognition.objectives import language_loss

pytestmark = pytest.mark.unit


def test_decoder_only_sees_slots_and_memorizes_single_example():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    cfg = Config()
    tok = Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', 'v1'])
    anchor = Anchor(cfg).requires_grad_(False)
    slots = anchor.answers(torch.tensor([9]))
    decoder = TextDecoder(cfg, tok, replacement=True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=.01)
    tokens = tok.batch(['v1'])
    for _ in range(25):
        optimizer.zero_grad()
        loss = language_loss(decoder(slots, tokens[:, :-1]), tokens[:, 1:]).mean()
        loss.backward()
        optimizer.step()
    assert decoder.decode(slots)[0].text == 'v1'
    assert decoder.decode(slots) == decoder.decode(slots)
    assert all(p.grad is None for p in anchor.parameters())
    with pytest.raises(ValueError, match='length'):
        tok.batch([' '.join(['v1'] * 96)])
    encoded = TextEncoder(cfg, tok).encode(['v1'])
    assert isinstance(encoded, Slots) and encoded.values.shape == (1, 8, 32)


def test_padding_excluded_from_token_loss():
    logits = torch.zeros(1, 2, 5)
    labels = torch.tensor([[4, 0]])
    original = language_loss(logits, labels)
    logits[0, 1, 2] = 900
    assert torch.equal(original, language_loss(logits, labels))
