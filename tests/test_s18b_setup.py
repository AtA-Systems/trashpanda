from collections import Counter
import json

import pytest
import torch
from tokenizers import Tokenizer

from scripts.run_s18b import load
from scripts.s18b_prepare import (BANK_PIN, BOS, EOS, decode_text, encode_text,
                                  inventory, prepare, verify_bank)
from scripts.s18b_data import batch

pytestmark = pytest.mark.acceptance


def test_text_is_train_only_reversible_and_position_neutral():
    _, tok = inventory(batch(0))
    left = encode_text(tok, 'Eva studies. Alba reads.')
    right = encode_text(tok, 'Alba studies. Eva reads.')
    assert left != right and Counter(left) == Counter(right)
    for text in ('una habitación para cocinar', 'Rocío', 'a timepiece'):
        seq = encode_text(tok, text, output=True)
        assert seq[0] == BOS and decode_text(tok, seq[1:]) == text
        assert decode_text(tok, seq[1:-1]) is None
        assert decode_text(tok, seq[1:]+[BOS]) is None
    assert decode_text(tok, [EOS]) is None
    with pytest.raises(ValueError):
        encode_text(tok, 'rojo ' * 200)


def test_preparation_does_not_need_local_data(tmp_path):
    pack = prepare(4)
    assert pack['manifest']['bank'] is None
    assert pack['train']['fields'].shape == (4,16,8,8)
    tok = Tokenizer.from_str(pack['tokenizer'])
    assert tok.get_vocab_size() == pack['manifest']['vocab']
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest'):
        verify_bank(tmp_path, tok, set())
    # Synthetic in-memory receipt for exercising the hash guards, not a panel run.
    pack['manifest'].update(bank_pin=BANK_PIN, bank=dict(inputs=7840,bag_pairs=1000))
    (tmp_path/'manifest.json').write_text(json.dumps(pack['manifest']))
    torch.save(pack,tmp_path/'stream.pt')
    assert load(tmp_path)['labels'] == pack['labels']
    pack['train']['codes'][0,0,0] += 1
    torch.save(pack,tmp_path/'stream.pt')
    with pytest.raises(ValueError, match='stream mismatch'):
        load(tmp_path)


def test_passage_supervision_cannot_depend_on_question():
    from scripts.s18b_prepare import check_independence, training_batch
    pack = prepare(4)
    assert check_independence(pack['train'])['passage_es'] > 0
    assert all(x.dtype == torch.long for x in training_batch(pack, 3).values())
    with pytest.raises(IndexError):
        training_batch(pack, -1)
    train = pack['train']
    train['passage_en'][0, 1] = train['passage_en'][0, 0]
    train['fields'][0, 1, 0, 0] = 0
    with pytest.raises(ValueError, match='independent supervision'):
        check_independence(train)
