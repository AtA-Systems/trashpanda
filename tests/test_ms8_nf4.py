import pytest

from scripts.ms8_nf4 import design, middle
from scripts.ms8_quant_arc import ARMS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("arm", ARMS)
def test_partition(arm):
    donors, depth, count = design(arm)
    assert all(x in donors for x in arm[-3:])
    assert arm[-3] == arm[-1]
    assert (depth, count) in ((36, 4022468096), (48, 14770033664))
    assert [
        i for i in range(depth) if middle(f"model.layers.{i}.mlp.up_proj.weight", depth)
    ] == list(range(depth // 4, depth * 3 // 4))
    assert not middle("lm_head.weight", depth)
    with pytest.raises(ValueError):
        middle(f"model.layers.{depth}.self_attn.q_proj.weight", depth)


def test_no_cross_family():
    with pytest.raises(ValueError):
        design("Q14TIT")
