from unittest.mock import Mock

import pytest
import torch

from scripts import ms8_merge as merge

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["Tesla T4", "NVIDIA T4"])
def test_single_t4(name):
    cuda = Mock()
    cuda.device_count.return_value = 1
    cuda.get_device_name.return_value = name
    merge._require_t4(cuda)
    cuda.get_device_name.assert_called_once_with(0)


@pytest.mark.parametrize("count,name", [(0, None), (2, "Tesla T4"), (1, "NVIDIA A100")])
def test_reject_other_hardware(count, name):
    cuda = Mock()
    cuda.device_count.return_value = count
    cuda.get_device_name.return_value = name
    with pytest.raises(RuntimeError, match="one visible T4"):
        merge._require_t4(cuda)
    if count != 1:
        cuda.get_device_name.assert_not_called()


def test_independent_sharding_and_exact_coverage():
    params = dict.fromkeys(["model.embed_tokens.weight", "a", "b", "model.norm.weight"])
    left = dict.fromkeys(params, "i")
    right = {**dict.fromkeys(params, "t"), "a": "t2", "b": "t2"}
    assert merge._groups(params, left, right) == {
        ("i", "t"): ["model.embed_tokens.weight", "model.norm.weight"],
        ("i", "t2"): ["a", "b"],
    }
    with pytest.raises(ValueError, match="I parameter coverage"):
        merge._groups(params, {**left, "lm_head.weight": "i"}, right)
    del right["b"]
    with pytest.raises(ValueError, match="T parameter coverage"):
        merge._groups(params, left, right)


class Slices:
    def __init__(self, tensor):
        self.tensor = tensor
        self.blocks = []

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, block):
        self.blocks.append(block)
        return self.tensor[block]


@pytest.mark.parametrize("shape", [(5,), (5, 2)])
def test_streamed_midpoint_before_rounding(shape):
    # Casting the donors first loses the residual; summing in FP16 overflows.
    a = torch.tensor([65536.0, 60000, 1.0004, 3, -7]).reshape(5, -1).expand(5, 2)
    b = (
        torch.tensor([-65536.0, 60000, -1, 5, 3], dtype=torch.bfloat16)
        .view(5, 1)
        .expand(5, 2)
    )
    if len(shape) == 1:
        a, b = a[:, 0], b[:, 0]
    left, right = Slices(a.clone()), Slices(b.clone())
    target = torch.full(shape, torch.nan, dtype=torch.float16)
    merge._merge_into(target, left, right, chunk_elements=2 * target[0].numel())
    assert left.blocks == right.blocks == [slice(0, 2), slice(2, 4), slice(4, 5)]
    assert torch.equal(target, ((a + b.float()) / 2).half())
    assert torch.equal(left.tensor, a) and torch.equal(right.tensor, b)


def test_reject_broadcast_before_reading():
    target = torch.empty(3, 2, dtype=torch.float16)
    left, right = Slices(target), Slices(torch.ones(3, 1))
    with pytest.raises(ValueError, match="shapes"):
        merge._merge_into(target, left, right)
    assert not left.blocks and not right.blocks
