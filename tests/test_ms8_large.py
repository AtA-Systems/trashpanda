import pytest

from scripts.ms8_large import ARMS, prompt_fingerprint
from scripts.ms8_nf4 import LARGE, design
from scripts.ms8_repair import ARMS as ORIGINAL
from scripts.ms8_svd import CODER, REVISION

pytestmark = pytest.mark.unit


def test_registered_donors():
    assert ORIGINAL == ("C7", "III", "TIT")
    assert list(ARMS.values()) == ["C14CCC", "C14III", "C14ICI", "C14ICI"]
    for name in ARMS.values():
        donors, depth, count = design(name)
        assert donors == {"C": (CODER, REVISION), "I": LARGE["I"]}
        assert (depth, count) == (48, 14770033664)
    with pytest.raises(ValueError):
        design("C14CIC")


def test_fingerprint_covers_last_request():
    class Dummy:
        n = 0

        def apply_chat_template(self, turns, tokenize, add_generation_prompt):
            assert turns and not tokenize and add_generation_prompt
            return turns[-1]["content"]

        def __call__(self, text, add_special_tokens):
            assert not add_special_tokens
            self.n += 1
            return {"input_ids": [len(text), self.n]}

    a, b = Dummy(), Dummy()
    assert prompt_fingerprint(a) == prompt_fingerprint(b)
    assert a.n == b.n == 24
    assert prompt_fingerprint(a) != prompt_fingerprint(Dummy())
