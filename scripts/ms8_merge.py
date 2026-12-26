"""MS8 uniform 50:50 control. Assembly only; no benchmark entry point."""

import json
from pathlib import Path

if __package__:
    from .ms8_aime import MODELS
else:
    from ms8_aime import MODELS


def _require_t4(cuda):
    if cuda.device_count() != 1 or cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("expected exactly one visible T4")


def _groups(params, instruct, thinking):
    # Both pinned checkpoints serialize the tied pair under the embedding key.
    for donor, index in (("I", instruct), ("T", thinking)):
        if index.keys() != params.keys():
            raise ValueError(
                f"{donor} parameter coverage: {index.keys() ^ params.keys()}"
            )
    groups = {}
    for name in params:
        groups.setdefault((instruct[name], thinking[name]), []).append(name)
    return groups


def _merge_into(target, left, right, *, chunk_elements=2**20):
    import torch

    if target.dtype != torch.float16 or any(
        tuple(source.get_shape()) != target.shape for source in (left, right)
    ):
        raise ValueError("expected FP16 destination and matching donor shapes")
    rows = max(1, chunk_elements // target[0].numel())
    for start in range(0, len(target), rows):
        block = slice(start, min(start + rows, len(target)))
        # Never modify an mmap view, even if a checkpoint already stores FP32.
        mean = left[block].to(dtype=torch.float32, copy=True)
        mean.add_(right[block].float()).mul_(0.5)
        target[block].copy_(mean.half())


def assemble_merge():
    """Return the tied FP16 midpoint on cuda:0 and the pinned Instruct tokenizer."""
    import torch

    _require_t4(torch.cuda)
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def file(donor, name):
        repo, revision = MODELS[donor]
        return hf_hub_download(repo, name, revision=revision)

    def index(donor):
        path = file(donor, "model.safetensors.index.json")
        return json.loads(Path(path).read_text())["weight_map"]

    repo, revision = MODELS["I"]
    tokenizer = AutoTokenizer.from_pretrained(
        repo, revision=revision, padding_side="left"
    )
    # Reuse one resident model for its config and initialized non-parameter buffers.
    # Read BOTH originals below: the FP16 shell is not a midpoint operand.
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, dtype=torch.float16, device_map={"": 0}
    ).eval()
    if (
        model.config.num_hidden_layers != 36
        or not model.config.tie_word_embeddings
        or model.lm_head.weight is not model.model.embed_tokens.weight
    ):
        raise ValueError("expected tied 36-layer Qwen3")
    params = dict(model.named_parameters())
    groups = _groups(params, index("I"), index("T"))
    with torch.no_grad():
        for (a, b), names in groups.items():
            with (
                safe_open(file("I", a), framework="pt", device="cpu") as left,
                safe_open(file("T", b), framework="pt", device="cpu") as right,
            ):
                for name in names:
                    _merge_into(
                        params[name], left.get_slice(name), right.get_slice(name)
                    )
        probe = tokenizer("A short test", return_tensors="pt").to("cuda:0")
        if not torch.isfinite(model(**probe).logits).all():
            raise ValueError("non-finite merge probe logits")
    return model, tokenizer
