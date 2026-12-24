"""CPU-only checks using synthetic pairs and a randomly initialized HF ranker."""

import pytest
import torch

from trashpanda.cognition.wiki_core import WikiCore


@pytest.fixture
def core():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(731)
        yield WikiCore()


def test_parameter_groups_and_initialization(core):
    backbone = list(core.backbone_parameters())
    assert len(set(backbone)) == len(backbone)
    assert sum(p.numel() for p in backbone) == 4_369_408
    assert sum(p.numel() for p in core.parameters() if p.requires_grad) == 4_991_873
    assert not core.backbone.words.weight[0].any()
    assert core.backbone.words.weight.std().item() == pytest.approx(0.02, rel=0.01)


@pytest.mark.parametrize("k", [1, 5])
def test_action_last_and_gradients(core, k):
    ids = torch.randint(1, 200, (2, k, 8))
    ids[..., -2:] = 0
    ids[1, -1] = 0
    features = torch.randn(2, k, 16, requires_grad=True)
    logits = core(ids, torch.zeros_like(ids), features)
    assert logits.shape == (2, k + 1)
    assert torch.isneginf(logits[1, k - 1])
    assert logits[:, -1].isfinite().all()
    (-logits.log_softmax(-1)[:, -1].mean()).backward()
    assert all(p.grad.isfinite().all() for p in core.parameters())
    assert core.action.grad.abs().sum(1).ne(0).tolist() == [k == 1, k == 5]
    assert features.grad[0].any() and not features.grad[1, -1].any()
    assert core.backbone.words.weight.grad[1:].any()


@torch.no_grad()
def test_padding_and_set_equivariance(core):
    core.eval()
    ids = torch.randint(1, 200, (2, 5, 7))
    ids[:, -2:] = 0
    types = torch.randint(2, ids.shape)
    features = torch.randn(2, 5, 16)
    expected = core(ids, types, features)
    assert expected[:, 3:5].isneginf().all()
    assert expected[:, :3].isfinite().all()
    features[:, -2:] += 100
    ids = torch.nn.functional.pad(ids, (0, 3))
    types = torch.nn.functional.pad(types, (0, 3), value=1)
    order = [4, 2, 1, 3, 0]
    actual = core(ids[:, order], types[:, order], features[:, order])
    torch.testing.assert_close(actual, expected[:, order + [5]])


@torch.no_grad()
def test_ranker_parity_and_strict_loading(core):
    hf = pytest.importorskip("transformers")
    config = hf.BertConfig(
        hidden_size=128,
        num_attention_heads=2,
        num_hidden_layers=2,
        intermediate_size=512,
        num_labels=1,
    )
    ranker = hf.BertForSequenceClassification(config).eval()
    # Make even normally identical biases and layer norms distinguishable.
    for parameter in ranker.parameters():
        if parameter.ndim == 1:
            parameter.add_(torch.randn_like(parameter) * 0.02)
    state = ranker.state_dict()
    state["bert.embeddings.position_ids"] = torch.arange(512)[None]
    original = core.project.weight.clone()
    core.load_ranker(state)
    core.eval()
    torch.testing.assert_close(core.project.weight, original)

    ids = torch.randint(1, 30522, (4, 17))
    ids[1, 9:] = 0
    types = torch.randint(2, ids.shape)
    reference = ranker.bert(
        input_ids=ids, token_type_ids=types, attention_mask=ids.ne(0).long()
    ).last_hidden_state[:, 0]
    torch.testing.assert_close(core.backbone(ids, types, ids.eq(0)), reference)

    with pytest.raises(ValueError, match="unexpected"):
        core.load_ranker({**state, "classifier.extra": torch.zeros(1)})
    key = "bert.encoder.layer.1.attention.self.key.weight"
    with pytest.raises(ValueError, match="wrong shape"):
        core.load_ranker({**state, key: state[key][:-1]})
    del state[key]
    with pytest.raises(ValueError, match="missing"):
        core.load_ranker(state)
