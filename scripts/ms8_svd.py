"""Replace the assembled MS8 Coder middle's down projections in place."""

import gc
import json
import sys
import time
from pathlib import Path

CODER = "Qwen/Qwen2.5-Coder-14B-Instruct"
REVISION = "aedcc2d42b622764e023cf882b6652e646b95671"
LAYERS = range(12, 36)
OUT, IN, RANK = 5120, 13824, 3072


def _truncate(weight, rank):
    """Return input and output factors in execution order, plus squared energy kept."""
    import torch

    if weight.ndim != 2 or not 0 < rank <= min(weight.shape):
        raise ValueError("invalid matrix or rank")
    w = weight.float()
    values, vectors = torch.linalg.eigh(w @ w.T)
    # Ascending eigenvalues are sigma**2, up to FP32 roundoff near zero.
    values.clamp_min_(0)
    total = values.sum()
    if not (0 < total.item() < float("inf")):
        raise ValueError("invalid spectrum")
    top = values[-rank:]
    retained = (top.sum() / total).clamp_max(1).item()
    u = vectors[:, -rank:]
    scale = top.sqrt().sqrt()
    # U.T W = Sigma V.T. Null directions contribute zero to both factors.
    first = u.T @ w
    first.div_(scale.masked_fill(scale == 0, float("inf"))[:, None])
    second = (u * scale).contiguous()
    return first, second, retained


def _linear(weight, bnb):
    import torch

    rows, cols = weight.shape
    lo, hi = torch.aminmax(weight)
    if not (-65504 <= lo.item() <= hi.item() <= 65504):
        raise ValueError("factor outside finite FP16 range")
    # Skip materializing random dense weights. Quantize only this factor.
    layer = bnb.nn.Linear4bit(
        cols,
        rows,
        bias=False,
        compute_dtype=torch.float16,
        compress_statistics=False,
        quant_type="nf4",
        device="meta",
    )
    layer.weight = bnb.nn.Params4bit(
        weight.half(),
        requires_grad=False,
        compress_statistics=False,
        quant_type="nf4",
        module=layer,
    ).to("cuda")
    layer.quant_state = layer.weight.quant_state
    _check_linear(layer, rows, cols, bnb)
    return layer


def _check_linear(layer, rows, cols, bnb):
    import torch

    if (
        not isinstance(layer, bnb.nn.Linear4bit)
        or (layer.out_features, layer.in_features) != (rows, cols)
        or layer.bias is not None
        or layer.compute_dtype != torch.float16
        or not layer.weight.is_cuda
        or layer.weight.dtype != torch.uint8
        or layer.weight.quant_type != "nf4"
        or layer.weight.compress_statistics
        or layer.weight.quant_state is None
        or tuple(layer.weight.quant_state.shape) != (rows, cols)
    ):
        raise ValueError(
            "expected CUDA NF4 projection, FP16 compute, no double quantization"
        )


def _relative_error(weight, first, second, tile=128):
    """Relative Frobenius error; materialize only a row tile of the product."""
    import torch

    error = weight.new_zeros(())
    for start in range(0, weight.shape[0], tile):
        rows = slice(start, start + tile)
        delta = second[rows] @ first - weight[rows]
        error += delta.square_().sum()
    return (error.sqrt() / torch.linalg.vector_norm(weight)).item()


def _replace(mlp, path, key, bnb):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as shard:
        source = shard.get_tensor(key)
        if tuple(source.shape) != (OUT, IN) or not source.is_floating_point():
            raise ValueError(key)
        weight = source.to(device="cuda", dtype=torch.float32)
        del source
    first, second, retained = _truncate(weight, RANK)
    before = _relative_error(weight, first, second)
    a = _linear(first, bnb)
    del first
    b = _linear(second, bnb)
    del second

    def unpack(layer):
        param = layer.weight
        return bnb.functional.dequantize_4bit(param.data, param.quant_state).float()

    after = _relative_error(weight, unpack(a), unpack(b))
    if not (0 <= before <= 1.001 and 0 <= after < float("inf")):
        raise ValueError("invalid reconstruction error")
    mlp.down_proj = torch.nn.Sequential(a, b).eval()
    return retained, before, after


def factorize_middle(model):
    """Mutate an evaluated NF4 assembly; discard it on error. Resets CUDA peaks."""
    import torch

    cuda = torch.cuda
    if cuda.device_count() != 1 or cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("one T4 required")

    import bitsandbytes as bnb
    from huggingface_hub import hf_hub_download

    if bnb.__version__ != "0.49.2":
        raise RuntimeError("bitsandbytes==0.49.2 required")
    layers = model.model.layers
    if (
        model.training
        or len(layers) != 48
        or any(not p.is_cuda for p in model.parameters())
    ):
        raise ValueError("expected evaluated 48-layer CUDA assembly")

    def cached(name):
        return hf_hub_download(CODER, name, revision=REVISION, local_files_only=True)

    index_path = Path(cached("model.safetensors.index.json"))
    index = json.loads(index_path.read_text())["weight_map"]
    targets = {}
    for i in LAYERS:
        _check_linear(layers[i].mlp.down_proj, OUT, IN, bnb)
        key = f"model.layers.{i}.mlp.down_proj.weight"
        targets[i] = cached(index[key]), key

    gc.collect()
    cuda.synchronize()
    before = cuda.memory_allocated()
    prior_peak = cuda.max_memory_allocated()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    energy, errors = {}, {}
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for i, (path, key) in targets.items():
            energy[key], pre, post = _replace(layers[i].mlp, path, key, bnb)
            errors[key] = {"before_nf4": pre, "after_nf4": post}
            # Params4bit may reference its owning module, keeping old weights alive.
            gc.collect()
            print(
                f"SVD {key}: retained energy {energy[key]:.6f}",
                file=sys.stderr,
                flush=True,
            )
    cuda.synchronize()
    original = len(LAYERS) * OUT * IN
    compressed = len(LAYERS) * RANK * (OUT + IN)
    return {
        "source": CODER,
        "revision": REVISION,
        "layers": list(LAYERS),
        "projection": "mlp.down_proj",
        "original_shape": [OUT, IN],
        "factor_shapes_in_execution_order": [[RANK, IN], [OUT, RANK]],
        "rank": RANK,
        "method": "FP32 eigh(W @ W.T), split sqrt singular values",
        "bitsandbytes": bnb.__version__,
        "format": "independent NF4 factors, FP16 compute, no double quantization",
        "prequantization_squared_spectrum_fraction_retained": energy,
        "relative_frobenius_error": errors,
        "target_logical_parameters_before": original,
        "target_logical_parameters_after": compressed,
        "logical_parameters_saved": original - compressed,
        "target_logical_fraction_saved": 1 - compressed / original,
        "cuda_allocated_bytes_before": before,
        "cuda_peak_allocated_bytes_before": prior_peak,
        "cuda_allocated_bytes_after": cuda.memory_allocated(),
        "cuda_peak_allocated_bytes_during_transform": cuda.max_memory_allocated(),
        "decomposition_and_requantization_seconds": time.perf_counter() - start,
    }
