"""All-layer FP32 sensitivity and reversible channel removal for the small coder."""

import argparse
import base64
import hashlib
import json
import math
import random
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from . import ms8_dosecases, ms8_repair, ms8_traincases
from . import ms8_small as small
from . import ms8_specialize as calibration


def assistant_loss(model, tok, question, answer, backward=False):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=True,
        add_generation_prompt=True,
    )
    target = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = prefix + target[:-1]
    if not prefix or len(ids) > 1024 or len(target) < 2:
        raise ValueError("length")
    device = model.model.embed_tokens.weight.device
    x = (
        model.model.embed_tokens(torch.tensor([ids], device=device))
        .detach()
        .requires_grad_(backward)
    )
    with torch.set_grad_enabled(backward):
        h = model.model(inputs_embeds=x, use_cache=False).last_hidden_state[
            0, len(prefix) - 1 :
        ]
        logits = model.lm_head(h)
        loss = F.cross_entropy(logits, torch.tensor(target, device=device))
        if not loss.isfinite():
            raise ValueError("nonfinite loss")
        if backward:
            loss.backward()
    return loss.item()


def sensitivity(model, objective):
    """Per layer, sum |activation * gradient| across input and target positions."""
    layers = model.model.layers
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("expected frozen model")
    values = {}

    def capture(i):
        def hook(module, args):
            x = args[0]

            def collect(grad):
                if i in values:
                    raise ValueError("duplicate gradient")
                values[i] = (x.detach() * grad).abs().sum(dim=(0, 1)).cpu()

            x.register_hook(collect)

        return hook

    handles = []
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(capture(i)))
        objective()
        if len(values) != len(layers):
            raise ValueError("missing gradient")
        return torch.stack([values[i] for i in range(len(layers))])
    finally:
        for h in handles:
            h.remove()


def select(code, other, k=45):
    if (
        code.ndim != 3
        or other.ndim != 3
        or code.shape[1:] != other.shape[1:]
        or not 0 < 2 * k <= code.shape[-1]
    ):
        raise ValueError("shape")
    rng = random.Random(42)
    target = []
    random_rows = []
    for i in range(code.shape[1]):
        ids = calibration.choose(code[:, i], other[:, i], k)
        pool = sorted(set(range(code.shape[2])) - set(ids))
        target.append(ids)
        random_rows.append(sorted(rng.sample(pool, k)))
    return {"target": target, "random": random_rows}


@contextmanager
def remove_channels(model, selection):
    """Zero the contribution at down_proj input; no parameter writes."""
    handles = []

    def mask(ids):
        def hook(module, args):
            return (args[0].index_fill(-1, ids, 0),)

        return hook

    try:
        for layer, rows in zip(model.model.layers, selection, strict=True):
            proj = layer.mlp.down_proj
            if (
                not rows
                or len(rows) != len(set(rows))
                or any(
                    type(i) is not int or not 0 <= i < proj.in_features for i in rows
                )
            ):
                raise ValueError("indices")
            ids = torch.tensor(rows, device=proj.weight.device)
            handles.append(proj.register_forward_pre_hook(mask(ids)))
        yield
    finally:
        for h in handles:
            h.remove()


ENGLISH = (
    ("Complete with one word: Each of these machines ___ ready.", "is"),
    ("Rewrite in the past tense: She writes a letter.", "She wrote a letter."),
    ("Give the plural of mouse. One word.", "mice"),
    ("Who left first? Sam left after Kim. Reply with a name.", "Kim"),
    ("Which word means rapid: slow or fast? One word.", "fast"),
    ("Write the opposite of empty. One word.", "full"),
)
REASONING = (
    (
        "A is taller than B. B is taller than C. Who is shortest? Answer with a letter.",
        "C",
    ),
    ("If all zogs are red and Max is a zog, is Max red? Reply yes or no.", "yes"),
    ("A box has 7 pens. I remove 3 and add 2. How many remain? Just the number.", "6"),
    ("The pattern is 3, 6, 12, 24. Double again. Just the number.", "48"),
    ("What day is two days after Friday? One word.", "Sunday"),
    (
        "All mugs are blue. This item is green, not blue. Can it be a mug? Reply yes or no.",
        "no",
    ),
)


def panels():
    def paired(cases):
        return [
            (ms8_repair.request(c, s), ms8_traincases.answer(c))
            for c in cases
            for s in ("plain", "negative")
        ]

    fit = {"code": paired(ms8_traincases.cases()[32:]), "other": calibration.CAL}
    probes = {
        "code": paired(ms8_dosecases.cases()),
        "other": calibration.PROBE,
        "english": ENGLISH,
        "reasoning": REASONING,
    }
    pools = [*fit.values(), *probes.values()]
    if (
        list(map(len, pools)) != [8, 9, 24, 9, 6, 6]
        or len({q for pool in pools for q, _ in pool}) != 62
    ):
        raise ValueError("split")
    return fit, probes


def plan():
    return {
        "model": small.MODEL,
        "revision": small.REV,
        "dtype": "float32",
        "seed": 42,
        "channels": 45,
        "layers": 24,
        "panel_sha256": small.he.digest(json.dumps(panels())),
    }


def encode(x):
    return base64.b64encode(x.contiguous().numpy().tobytes()).decode("ascii")


def decode(data, n):
    raw = base64.b64decode(data, validate=True)
    if len(raw) != n * 24 * 4864 * 4:
        raise ValueError("tensor size")
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(n, 24, 4864)


def run():
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in small.gen.GPUS
    ):
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    model, tok = small.load("fp32")
    print(
        json.dumps(
            {
                "plan": plan(),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "load_s": time.monotonic() - start,
            }
        ),
        flush=True,
    )
    fit, probes = panels()
    scores = {
        key: torch.stack(
            [
                sensitivity(
                    model, partial(assistant_loss, model, tok, *pair, backward=True)
                )
                for pair in pool
            ]
        )
        for key, pool in fit.items()
    }
    selected = select(**scores)
    print(
        json.dumps(
            {"scores": {k: encode(v) for k, v in scores.items()}, "selected": selected}
        ),
        flush=True,
    )

    def measure():
        return {
            k: [assistant_loss(model, tok, *pair) for pair in pool]
            for k, pool in probes.items()
        }

    stock = measure()
    print(json.dumps({"stock": stock}, allow_nan=False), flush=True)
    for mode in ("target", "random"):
        with remove_channels(model, selected[mode]):
            values = measure()
        restored = measure()
        if restored != stock or any(p.grad is not None for p in model.parameters()):
            raise ValueError("restoration")
        print(
            json.dumps({mode: values, "restored": restored}, allow_nan=False),
            flush=True,
        )
    torch.cuda.synchronize()
    print(
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "peak": torch.cuda.max_memory_allocated(),
            }
        ),
        flush=True,
    )


def validate(values):
    _, probes = panels()
    if set(values) != set(probes):
        raise ValueError("panels")
    for k, pairs in probes.items():
        if len(values[k]) != len(pairs) or not all(
            type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values[k]
        ):
            raise ValueError("measurement")


def summary(values):
    validate(values)
    result = {k: mean(v) for k, v in values.items()}
    for j, k in enumerate(("portuguese", "japanese", "facts")):
        result[k] = mean(values["other"][j * 3 : j * 3 + 3])
    return result


def receipt(data):
    lines = data.decode().splitlines()
    if len(lines) != 6:
        raise ValueError("incomplete")
    h, raw, base, t, r, f = [
        json.loads(line, object_pairs_hook=small.gen._object) for line in lines
    ]
    if (
        set(h) != {"plan", "gpu", "torch", "cuda", "transformers", "load_s"}
        or h["plan"] != plan()
        or h["gpu"] not in small.gen.GPUS
        or h["transformers"] != "4.57.6"
    ):
        raise ValueError("header")
    if (
        set(f) != {"seconds", "peak"}
        or not 0 < h["load_s"] < f["seconds"]
        or not math.isfinite(f["seconds"])
        or not 0 < f["peak"] < 16 * 2**30
    ):
        raise ValueError("resource")
    selection = select(
        decode(raw["scores"]["code"], 8), decode(raw["scores"]["other"], 9)
    )
    if selection != raw["selected"]:
        raise ValueError("selection")
    if base["stock"] != t["restored"] or base["stock"] != r["restored"]:
        raise ValueError("restore")
    values = {"stock": base["stock"], "target": t["target"], "random": r["random"]}
    means = {k: summary(v) for k, v in values.items()}
    delta = {k: means["target"][k] - means["random"][k] for k in means["stock"]}
    return {
        "header": h,
        "footer": f,
        "selection": selection,
        "values": values,
        "means": means,
        "target_minus_random": delta,
        "private_sha256": hashlib.sha256(data).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(receipt(args.verify.read_bytes()), indent=2, allow_nan=False))
    else:
        run()
