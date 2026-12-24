import pytest

from scripts.ms7_prepare import features, fp, subject

pytestmark = pytest.mark.unit


def test_local_conceals_rank():
    a = features(["some", "words"], ["some"], ["words"], None, 8, 12)
    assert a == features(["some", "words"], ["some"], ["words"], None, 0, 0)
    assert len(a) == 16 and a[-4:] == [1.0, 0, 0, 0]
    assert features(["a"], ["b"], [], 2, 1, 2)[-3:-1] == [1 / 3, 0.5]


def test_topic_and_near_duplicate():
    assert subject("Venus (planet)") == subject("VENUS")
    a = " ".join(map(str, range(100)))
    assert fp(a) & fp(a + " later")
    assert not fp(a) & fp("an unrelated passage")
