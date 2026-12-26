"""MS8 synthetic core fit. No benchmark inputs. Run in a fresh single-T4 process.

python -m scripts.ms8_fit OUT --combo III [--resume FILE --sha256 HEX]
Keep the last complete JSON receipt and its file together. For inference call
load_core(plan('III'), path, digest, combo='TIT') under the same software stack;
use the returned model under torch.inference_mode(). Only the shell may change.
"""

import argparse
import hashlib
import io
import json
import os
import random
import tempfile
from pathlib import Path

if __package__:
    from .ms8_aime import MODELS, assemble
else:
    from ms8_aime import MODELS, assemble


LIMIT = 10 * 1024**2
RANK = 2
TARGETS = tuple((i, name) for i in range(9, 27) for name in ("q_proj", "v_proj"))


def example(seed, step):
    rng = random.Random(f"mod-v1:{seed}:{step}")
    m = rng.choice((11, 13, 17, 19, 23, 29, 31))
    x = rng.randrange(1, m)
    prompt = f"Start at {x}. After each operation reduce modulo {m}:"
    work = []
    for _ in range(3):
        a, b = rng.randint(2, 9), rng.randint(1, 9)
        prompt += f" multiply by {a} then add {b};"
        y = (x * a + b) % m
        work.append(f"({x} * {a} + {b}) mod {m} = {y}")
        x = y
    return prompt + " show each residue.", "\n".join(work) + f"\nFinal: {x}"


def plan(combo, steps=64, seed=42):
    if combo not in ("III", "TTT") or not 1 <= steps <= 1024 or not 0 <= seed < 2**32:
        raise ValueError("training plan")
    data = [example(seed, i) for i in range(steps)]
    return {
        "version": 1,
        "combo": combo,
        "base": list(MODELS[combo[1]]),
        "seed": seed,
        "steps": steps,
        "rank": RANK,
        "targets": [f"{i}.{name}" for i, name in TARGETS],
        "lr": 0.0003,
        "data_sha256": hashlib.sha256(json.dumps(data).encode()).hexdigest(),
    }


def check(state, expected, combo):
    if set(state) != {
        "plan",
        "step",
        "weights",
        "optimizer",
        "scaler",
        "cpu_rng",
        "cuda_rng",
    }:
        raise ValueError("incomplete bundle")
    if state["plan"] != expected or expected != plan(
        expected["combo"], expected["steps"], expected["seed"]
    ):
        raise ValueError("plan mismatch")
    if (
        len(combo) != 3
        or set(combo) - MODELS.keys()
        or combo[1] != expected["combo"][1]
    ):
        raise ValueError("core mismatch")
    if type(state["step"]) is not int or not 1 <= state["step"] <= expected["steps"]:
        raise ValueError("step")


def digest(data):
    if not 0 < len(data) < LIMIT:
        raise ValueError("bundle size")
    return hashlib.sha256(data).hexdigest()


def publish(directory, data, step):
    sha = digest(data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{step:04d}-{sha}.pt"
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(path), "step": step, "sha256": sha, "bytes": len(data)}


def restore(path, sha, expected, combo):
    with Path(path).open("rb") as f:
        data = f.read(LIMIT)
    if digest(data) != sha:
        raise ValueError("bundle digest")
    import torch

    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    check(state, expected, combo)
    return state


def setup(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("requires exactly one visible T4")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.manual_seed(seed)
    return torch


def build(torch, combo, state):
    nn = torch.nn

    class Update(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = nn.Linear(
                base.in_features, RANK, bias=False, device="cuda", dtype=torch.float32
            )
            self.up = nn.Linear(
                RANK, base.out_features, bias=False, device="cuda", dtype=torch.float32
            )
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            return self.base(x) + self.up(self.down(x.float())).to(x.dtype)

    with torch.no_grad():
        model, tok = assemble(combo)
    model.requires_grad_(False)
    params = {}
    for i, name in TARGETS:
        attn = model.model.layers[i].self_attn
        update = Update(getattr(attn, name))
        setattr(attn, name, update)
        params[f"{i}.{name}.down"] = update.down.weight
        params[f"{i}.{name}.up"] = update.up.weight
    if state is not None:
        saved = state["weights"]
        if list(saved) != list(params):
            raise ValueError("adapter order")
        with torch.no_grad():
            for key, p in params.items():
                w = saved[key]
                if (
                    w.shape != p.shape
                    or w.dtype != p.dtype
                    or not torch.isfinite(w).all()
                ):
                    raise ValueError(key)
                p.copy_(w)
    return model, tok, params


def load_core(expected, path, sha, combo):
    torch = setup(expected["seed"])
    state = restore(path, sha, expected, combo)
    model, tok, _ = build(torch, combo, state)
    return model.requires_grad_(False).eval(), tok


def loss_for(torch, model, tok, pair):
    prompt, answer = pair
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if prefix.rstrip().endswith("<think>"):
        answer = answer.replace("\nFinal:", "\n</think>\nFinal:")
    context = tok.encode(prefix, add_special_tokens=False)
    target = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    ids = torch.tensor([context + target], device="cuda")
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    return torch.nn.functional.cross_entropy(
        logits[0, len(context) - 1 :].float(), ids[0, len(context) :]
    )


def fit(directory, spec, resume=None, sha=None, checkpoint=None, stop_after=None):
    """Block on each checkpoint callback; a failed acknowledgement must raise."""
    if stop_after is not None and (
        type(stop_after) is not int
        or stop_after % 8
        or not 0 < stop_after < spec["steps"]
    ):
        raise ValueError("stop must be an intermediate checkpoint")
    combo, seed = spec["combo"], spec["seed"]
    if bool(resume) != bool(sha):
        raise ValueError("resume requires path and digest")
    if spec != plan(combo, spec["steps"], seed):
        raise ValueError("training plan")
    torch = setup(seed)
    state = restore(resume, sha, spec, combo) if resume else None
    if state and stop_after is not None and stop_after <= state["step"]:
        raise ValueError("stop precedes resume")
    model, tok, params = build(torch, combo, state)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    opt = torch.optim.AdamW(params.values(), lr=spec["lr"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    step = 0
    if state:
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step = state["step"]
    while step < spec["steps"]:
        opt.zero_grad(set_to_none=True)
        loss = loss_for(torch, model, tok, example(seed, step))
        if not torch.isfinite(loss):
            raise FloatingPointError("loss")
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:  # overflow: no optimizer update
            if scaler.get_scale() < 1 / 256:
                raise FloatingPointError("gradient overflow")
            continue
        step += 1
        if step % 8 == 0 or step == spec["steps"]:
            buf = io.BytesIO()
            torch.save(
                {
                    "plan": spec,
                    "step": step,
                    "weights": {k: v.detach() for k, v in params.items()},
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
                buf,
            )
            receipt = publish(directory, buf.getvalue(), step)
            print(json.dumps(dict(**receipt, plan=spec, loss=loss.item())), flush=True)
            if checkpoint is not None:
                checkpoint(receipt)
            if step == stop_after:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--combo", choices=("III", "TTT"), required=True)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if bool(args.resume) != bool(args.sha256):
        parser.error("--resume and --sha256 must be supplied together")
    fit(
        args.out,
        plan(args.combo, args.steps, args.seed),
        args.resume,
        args.sha256,
        stop_after=args.stop_after,
    )
