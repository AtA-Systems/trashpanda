from hashlib import sha256
import pytest
import torch
from scripts.ms5c1_prepare import encode
from scripts.s18b_ground import grounded
from scripts.s18b_prepare import inventory, encode_rows


def test_direct_packing_matches_language_system():
    rows = grounded(0)
    labels, tok = inventory(rows)
    idx = {s: i for i,s in enumerate(labels)}
    fields, codes = encode(rows, idx, sha256())
    control = encode_rows(rows, labels, tok)
    assert torch.equal(fields, control['fields']) and torch.equal(codes, control['codes'])
    with pytest.raises(ValueError):
        encode([dict(rows[0], answer=())], idx, sha256())
