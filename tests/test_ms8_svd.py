"""CPU-only checks of the decomposition, without loading or running a model."""

import pytest

from scripts.ms8_svd import _truncate

pytestmark = pytest.mark.unit
torch = pytest.importorskip("torch")


def test_split_spectrum_and_optimal_truncation():
    rng = torch.Generator(device="cpu").manual_seed(8)
    w = torch.randn(7, 13, generator=rng, device="cpu").bfloat16()
    first, second, fraction = _truncate(w, 4)
    assert first.shape == (4, 13)
    assert second.shape == (7, 4)
    assert first.dtype == second.dtype == torch.float32
    u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
    torch.testing.assert_close(second @ first, (u[:, :4] * s[:4]) @ vh[:4])
    # Both factors must carry sqrt(sigma), irrespective of vector signs/order.
    for gram in (first @ first.T, second.T @ second):
        torch.testing.assert_close(torch.linalg.eigvalsh(gram), s[:4].flip(0))
    assert fraction == pytest.approx((s[:4].square().sum() / s.square().sum()).item())


def test_null_direction_does_not_divide_by_zero():
    w = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], device="cpu")
    first, second, fraction = _truncate(w, 2)
    torch.testing.assert_close(second @ first, w)
    assert fraction == 1.0


@pytest.mark.parametrize("rank", [0, -1, 3])
def test_invalid_rank(rank):
    with pytest.raises(ValueError, match="rank"):
        _truncate(torch.ones(2, 5, device="cpu"), rank)


def test_undefined_energy_fraction():
    with pytest.raises(ValueError, match="spectrum"):
        _truncate(torch.zeros(2, 5, device="cpu"), 1)


def test_partial_last_tile_matches_dense_reference():
    from scripts.ms8_svd import _relative_error

    w = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    a, b, _ = _truncate(w, 1)
    ref = torch.linalg.vector_norm(b @ a - w) / torch.linalg.vector_norm(w)
    assert _relative_error(w, a, b, tile=2) == pytest.approx(ref.item(), abs=1e-6)
