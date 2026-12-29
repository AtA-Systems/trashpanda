"""One-block post-training study: frozen NF4 trunk, aligned assistant loss."""

import hashlib
import io
import json
import math
import random
from pathlib import Path

from .ms8_svd import CODER, REVISION

LIMIT = 10 * 1024**2
ARMS = ("target", "random", "lora")
# Small, explicit proxies, not representative estimates of language ability.
CAL = (
    ("Translate to Portuguese: The window is open.", "A janela está aberta."),
    ("Translate to Portuguese: We left early yesterday.", "Saímos cedo ontem."),
    ("Translate to Portuguese: I need two maps.", "Preciso de dois mapas."),
    ("Translate to Japanese: The train has arrived.", "電車が到着しました。"),
    ("Translate to Japanese: It is raining today.", "今日は雨が降っています。"),
    ("Translate to Japanese: This book is interesting.", "この本は面白いです。"),
    ("What river flows through Cairo?", "The Nile."),
    ("What is the capital of Canada?", "Ottawa."),
    ("Which planet has the Great Red Spot?", "Jupiter."),
)
PROBE = (
    ("Translate to Portuguese: My brother is asleep.", "Meu irmão está dormindo."),
    ("Translate to Portuguese: The flowers are red.", "As flores são vermelhas."),
    ("Translate to Portuguese: She bought a bicycle.", "Ela comprou uma bicicleta."),
    ("Translate to Japanese: Where is the station?", "駅はどこですか？"),
    ("Translate to Japanese: The water is cold.", "水が冷たいです。"),
    ("Translate to Japanese: I like music.", "音楽が好きです。"),
    ("What is the capital of Australia?", "Canberra."),
    ("Who wrote Pride and Prejudice?", "Jane Austen."),
    ("Which element has atomic number 79?", "Gold."),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan(arm, steps=64, seed=42):
    if arm not in ARMS or steps not in (16, 64) or seed != 42:
        raise ValueError("plan")
    files = ("specialize", "recycle", "traincases", "repair", "cases", "nf4", "svd")
    return {
        "arm": arm,
        "steps": steps,
        "seed": seed,
        "model": CODER,
        "revision": REVISION,
        "block": 47,
        "lr": 0.0005,
        "sources": {
            s: digest(Path(__file__).with_name(f"ms8_{s}.py").read_bytes())
            for s in files
        },
    }


def order(seed=42):
    seq = list(range(64))
    random.Random(seed).shuffle(seq)
    return seq


def choose(code, other, k=37):
    """Mean per-example L1-normalized saliency contrast; stable tie break."""

    import torch

    def pool(x):
        if (
            x.ndim != 2
            or not torch.isfinite(x).all()
            or (x < 0).any()
            or (x.sum(1) <= 0).any()
        ):
            raise ValueError("saliency")
        return (x / x.sum(1, keepdim=True)).mean(0)

    if code.shape[1] != other.shape[1] or not 0 < k <= code.shape[1]:
        raise ValueError("channels")
    score = pool(other) - pool(code)
    return torch.argsort(score, descending=True, stable=True)[:k].sort().values.tolist()


def features(model, tok, question, answer):
    """Gather only assistant positions. No gradients through the frozen trunk."""
    import torch

    turns = [{"role": "user", "content": question}]
    prefix = tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=True)
    target = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = prefix + target[:-1]
    if not prefix or len(ids) > 1024 or len(target) < 2:
        raise ValueError("length")
    captured = []

    def save(_module, args, output):
        captured.extend(
            v[0, len(prefix) - 1 :].detach().clone() for v in (args[0], output)
        )

    handle = model.model.layers[47].post_attention_layernorm.register_forward_hook(save)
    try:
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    finally:
        handle.remove()
    if len(captured) != 2 or any(len(x) != len(target) for x in captured):
        raise ValueError("feature alignment")
    return tuple(captured), torch.tensor(target, device="cuda")


def encode(state):
    import torch

    out = io.BytesIO()
    torch.save(state, out)
    if not 0 < out.tell() < LIMIT:
        raise ValueError("size")
    return out.getvalue()


def restore(path, sha, spec):
    import torch

    raw = Path(path).read_bytes()
    if len(raw) >= LIMIT or digest(raw) != sha:
        raise ValueError("digest")
    s = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (
        s["plan"] != spec
        or s["step"] not in range(8, spec["steps"] + 1, 8)
        or len(s["loss"]) != s["step"]
    ):
        raise ValueError("checkpoint identity")
    idx = s["indices"]
    if spec["arm"] == "lora":
        if idx is not None:
            raise ValueError("lora indices")
    elif len(idx) != 37 or sorted(set(idx)) != idx or min(idx) < 0 or max(idx) >= 13824:
        raise ValueError("indices")
    params = list(s["train"].values())
    if sum(v.numel() for v in params) != 568320 or not all(
        math.isfinite(v) for v in s["loss"]
    ):
        raise ValueError("train state")
    opt = s["optimizer"]
    (group,) = opt["param_groups"]
    if (
        group["lr"] != spec["lr"]
        or len(opt["state"]) != len(params)
        or set(group["params"]) != set(opt["state"])
    ):
        raise ValueError("optimizer")
    shapes = []
    for m in opt["state"].values():
        if m["step"].item() != s["step"] or m["exp_avg"].shape != m["exp_avg_sq"].shape:
            raise ValueError("moments")
        shapes.append(m["exp_avg"].shape)
        params.extend([m["exp_avg"], m["exp_avg_sq"]])
    if sorted(shapes) != sorted(v.shape for v in s["train"].values()) or not all(
        v.dtype == torch.float32 and torch.isfinite(v).all() for v in params
    ):
        raise ValueError("checkpoint tensors")
    return s


def fit(directory, spec, resume=None, sha=None, checkpoint=None, stop_after=None):
    import torch

    from .ms8_large import load
    from .ms8_recycle import Intervention, loss, saliency
    from .ms8_repair import request
    from .ms8_traincases import answer, cases

    arm = spec["arm"]
    if spec != plan(arm, spec["steps"]) or (resume is None) != (sha is None):
        raise ValueError("fit identity")
    saved = None if resume is None else restore(resume, sha, spec)
    start = 0 if saved is None else saved["step"]
    end = spec["steps"] if stop_after is None else stop_after
    if not start < end <= spec["steps"] or end % 8:
        raise ValueError("boundary")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model, tok = load("C14")
    model.requires_grad_(False)
    base = model.model.layers[47].mlp
    norm, head = model.model.norm, model.lm_head
    examples = [
        (request(c, s), answer(c)) for c in cases() for s in ("plain", "negative")
    ]
    if len(examples) != 72 or len({q for q, _ in examples}) != 72:
        raise ValueError("panel")

    def extract(pair):
        return features(model, tok, *pair)

    def importance(pairs):
        values = []
        for pair in pairs:
            x, y = extract(pair)
            values.append(saliency(base, x, norm, head, y))
        return torch.stack(values)

    idx = None
    if saved is not None:
        idx = saved["indices"]
    elif arm == "random":
        idx = sorted(random.Random(42).sample(range(13824), 37))
    elif arm == "target":
        idx = choose(importance(examples[64:]), importance(CAL))
    module = Intervention(base, arm, indices=idx, seed=42)
    params = [v for v in module.parameters() if v.requires_grad]
    if sum(p.numel() for p in params) != 568320:
        raise ValueError("budget")
    opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=0.01, foreach=False)
    history = []
    if saved is not None:
        module.restore_train_state(saved["train"])
        opt.load_state_dict(saved["optimizer"])
        history = list(saved["loss"])

    def probe(which):
        results = []
        for pair in PROBE:
            x, y = extract(pair)
            results.append(loss(which, x, norm, head, y).item())
        if not all(math.isfinite(v) for v in results):
            raise ValueError("probe")
        return results

    initial = (
        {"stock": probe(base), "initial": probe(module)}
        if saved is None
        else saved["initial"]
    )
    for step, i in enumerate(order()[start:end], start + 1):
        x, y = extract(examples[i])
        opt.zero_grad(set_to_none=True)
        ce = loss(module, x, norm, head, y, backward=True).item()
        if not math.isfinite(ce):
            raise ValueError("loss")
        g = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        history.append(ce)
        print(
            json.dumps(
                {
                    "step": step,
                    "example": i,
                    "tokens": len(y),
                    "ce": ce,
                    "grad_norm": g.item(),
                }
            ),
            flush=True,
        )
        if step % 8 == 0:
            state = {
                "plan": spec,
                "step": step,
                "indices": idx,
                "train": module.train_state(),
                "optimizer": opt.state_dict(),
                "loss": history,
                "initial": initial,
                "probe": probe(module),
            }
            data = encode(state)
            path = Path(directory) / f"step-{step}.pt"
            with path.open("xb") as f:
                f.write(data)
            receipt = {
                "path": str(path),
                "bytes": len(data),
                "sha256": digest(data),
                "step": step,
            }
            restore(path, receipt["sha256"], spec)
            if checkpoint is not None:
                checkpoint(receipt)
