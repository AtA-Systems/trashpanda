"""Integration checks require the local, frozen v2 stream; never fit a substitute."""
import pytest

from scripts import s18b2_parity as parity

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.skipif(not parity.STREAM.is_file(), reason='requires prepared v2 stream'),
]


@pytest.fixture(scope='module')
def tokenizer():
    return parity.load_tokenizer()


def test_pilot_receipt():
    report = parity.receipt()
    assert report['ok'] and not report['failures']
    assert set(report['pairs']) == {f'{family}/{lang}' for lang in ('en', 'es')
                                    for family in ('location', 'transfer', 'pos', 'same_pos', 'combined')}
    for counts in report['pairs'].values():
        assert 3 <= counts['passage_tokens'] <= 160
        assert 3 <= counts['question_tokens'] <= 160


def test_questions_and_normalization(tokenizer):
    check = parity.check_pair
    check(tokenizer, 'Alba, Inés.', 'Who?', 'INÉS , alba .', 'Who?')
    with pytest.raises(ValueError, match='questions differ'):
        check(tokenizer, 'A B', 'Who?', 'B A', 'who?')
    with pytest.raises(ValueError, match='unchanged'):
        check(tokenizer, 'A B', '?', 'a b', '?')
    with pytest.raises(ValueError, match='normalized passage bags'):
        check(tokenizer, 'A A B', '?', 'A B B', '?')
    with pytest.raises(ValueError, match='normalized passage bags'):
        check(tokenizer, 'A, B', '?', 'B A', '?')


def test_marker_inclusive_bounds(tokenizer):
    a, b = 'the ' * 157 + 'in', 'in ' + 'the ' * 157
    assert parity.check_pair(tokenizer, a, b, b, b) == dict(passage_tokens=160, question_tokens=160)
    for left, right, q in [(a + ' the', b + ' the', '?'), (a, b, b + 'the'), (a, b, ' ')]:
        with pytest.raises(ValueError, match='over-capacity'):
            parity.check_pair(tokenizer, left, q, right, q)


def test_bpe_mismatch_is_reported_not_dropped(monkeypatch):
    original = parity.encode_text
    changed = parity.PILOT['location', 'es'][1]

    def corrupt(tokenizer, text):
        ids = original(tokenizer, text)
        if text == changed:
            ids[1] += 1
        return ids

    monkeypatch.setattr(parity, 'encode_text', corrupt)
    report = parity.receipt()
    assert not report['ok'] and len(report['pairs']) == 9
    assert 'post-BPE' in report['failures']['location/es']


def test_wrong_tokenizer_pin(monkeypatch):
    monkeypatch.setattr(parity, 'TOKENIZER', '0' * 64)
    with pytest.raises(ValueError, match='unexpected v2'):
        parity.load_tokenizer()
