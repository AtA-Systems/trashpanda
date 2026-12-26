"""MS8 NF4 assembly. Use one T4; never place model blocks on the host."""

import json
from pathlib import Path

from .ms8_aime import MODELS

LARGE = {
    "B": ("Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9"),
    "I": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
}


def design(arm):
    if arm in ("Q4III", "Q4TTT", "Q4TIT"):
        return MODELS, 36, 4022468096
    if arm in ("Q14BBB", "Q14III", "Q14BIB"):
        return LARGE, 48, 14770033664
    if arm in ("C14CCC", "C14III", "C14ICI"):
        from .ms8_svd import CODER, REVISION

        return {"I": LARGE["I"], "C": (CODER, REVISION)}, 48, 14770033664
    raise ValueError("NF4 arm")


def middle(key, depth):
    if not key.startswith("model.layers."):
        return False
    i = int(key.split(".")[2])
    if not 0 <= i < depth:
        raise ValueError("layer")
    return depth // 4 <= i < 3 * depth // 4


def assemble_nf4(arm):
    import bitsandbytes as bnb
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("one T4 required")
    donors, depth, expected = design(arm)
    shell, core, _ = arm[-3:]
    repo, rev = donors[shell]
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=rev,
        quantization_config=config,
        dtype=torch.float16,
        device_map={"": 0},
    ).eval()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, padding_side="left")
    if model.config.num_hidden_layers != depth or (
        model.lm_head.weight is model.model.embed_tokens.weight
    ) != (depth == 36):
        raise ValueError("shell topology")
    quant = {
        name + ".weight": m
        for name, m in model.named_modules()
        if isinstance(m, bnb.nn.Linear4bit)
    }
    if len(quant) != 7 * depth or "lm_head.weight" in quant:
        raise ValueError("projection coverage")
    params = dict(model.named_parameters())

    def shape(key):
        return (
            (quant[key].out_features, quant[key].in_features)
            if key in quant
            else tuple(params[key].shape)
        )

    logical = sum(
        quant[k].in_features * quant[k].out_features if k in quant else p.numel()
        for k, p in params.items()
    )
    if logical != expected:
        raise ValueError("logical parameter count")
    if shell != core:
        repo, rev = donors[core]

        def fetch(name):
            return hf_hub_download(repo, name, revision=rev)

        index = json.loads(Path(fetch("model.safetensors.index.json")).read_text())[
            "weight_map"
        ]
        if index.keys() != params.keys():
            raise ValueError("incompatible donor keys")
        groups = {}
        for key in params:
            if middle(key, depth):
                groups.setdefault(index[key], []).append(key)
        for shard, keys in groups.items():
            with safe_open(fetch(shard), framework="pt", device="cpu") as f:
                for key in keys:
                    data = f.get_tensor(key)
                    if tuple(data.shape) != shape(key):
                        raise ValueError(key)
                    if key in quant:
                        layer = quant[key]
                        new = bnb.nn.Params4bit(
                            data.to(dtype=torch.float16, device="cuda"),
                            requires_grad=False,
                            compress_statistics=False,
                            quant_type="nf4",
                            module=layer,
                        ).to("cuda")
                        layer.weight = new
                        layer.quant_state = new.quant_state
                        del params[key]
                    else:
                        params[key].data.copy_(data)
    for key, param in model.named_parameters():
        if not param.is_cuda:
            raise ValueError("offload")
        if key in quant:
            if (
                param.quant_state is None
                or param.quant_type != "nf4"
                or param.compress_statistics
                or param.dtype != torch.uint8
            ):
                raise ValueError("NF4 state")
        elif param.dtype != torch.float16:
            raise ValueError("non-FP16 exception")
    with torch.no_grad():
        if not torch.isfinite(
            model(**tok("A short test", return_tensors="pt").to("cuda")).logits
        ).all():
            raise ValueError("nonfinite probe")
    return (
        model,
        tok,
        {
            "parameters": logical,
            "bitsandbytes": bnb.__version__,
            "projections": len(quant),
            "shell": donors[shell],
            "core": donors[core],
            "format": "NF4, FP16 compute, no double quantization",
        },
    )
