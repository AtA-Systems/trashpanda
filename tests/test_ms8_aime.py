from scripts.ms8_aime import extract, partition


def test_integer():
    assert extract(r"\boxed{11} then \boxed{ 007 }") == 7
    for text in [
        "5",
        r"\boxed{-1}",
        r"\boxed{1.0}",
        r"\boxed{1000}",
        r"\boxed{5} \boxed{x}",
    ]:
        assert extract(text) is None


def test_split():
    assert [partition(f"model.layers.{i}.a") for i in range(36)] == [0] * 9 + [
        1
    ] * 18 + [2] * 9
    assert partition("model.embed_tokens.weight") == 0
    assert partition("lm_head.weight") == partition("model.norm.weight") == 2
