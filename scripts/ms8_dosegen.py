"""First answers only. Redirect stdout to private JSONL; grade on the controller."""

import argparse
import json
import math
import re
import time
from pathlib import Path

from . import ms8_dose as dose
from . import ms8_repair as repair
from . import ms8_specialize as specialize
from .ms8_dosecases import cases

ENDPOINTS = {f"{a}{n}": (a, n) for a in dose.ARMS for n in (64, 512)}
ARMS = ("stock", *ENDPOINTS)
GPUS = ("Tesla T4", "NVIDIA T4")
BATCH = 4
SEED = 42


def panel():
    issues = cases()
    if len(issues) != 12 or len({c.key for c in issues}) != 12:
        raise ValueError("issue panel")
    return [(c, s) for c in issues for s in ("plain", "negative")]


def deployment(arm, sha):
    if arm not in ARMS:
        raise ValueError("arm")
    mode, step = ENDPOINTS.get(arm, (None, 0))
    if arm == "stock":
        if sha is not None:
            raise ValueError("stock pin")
    elif not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("checkpoint pin required")
    elif step == 64 and mode != "copied" and sha != dose.PINS[mode]:
        raise ValueError("032 pin")
    return {
        "base": "C14",
        "model": specialize.CODER,
        "revision": specialize.REVISION,
        "format": "NF4",
        "arm": arm,
        "step": step,
        "sha256": sha,
        "intervention": "target" if mode == "copied" else mode,
        "seed": SEED,
        "batch": BATCH,
        "cap": repair.CAP,
        "greedy": True,
    }


def checkpoint(arm, path, sha):
    deployment(arm, sha)
    if arm == "stock":
        if path is not None:
            raise ValueError("stock checkpoint")
        return None
    if not path:
        raise ValueError("checkpoint required")
    mode, step = ENDPOINTS[arm]
    # copied64 is a 042 pilot restart, not the target parent or a 64-step plan.
    source = specialize if step == 64 and mode != "copied" else dose
    spec = source.plan(mode)
    state = source.restore(path, sha, spec)
    if state["plan"] != spec or type(state["step"]) is not int or state["step"] != step:
        raise ValueError("endpoint identity")
    return state


def _install(model, mode, state):
    from .ms8_recycle import Intervention

    layer = model.model.layers[47]
    mlp = Intervention(layer.mlp, mode, indices=state["indices"], seed=SEED)
    mlp.restore_train_state(state["train"])
    layer.mlp = mlp.eval().requires_grad_(False)


def _identity(case, style):
    return {
        "key": case.key,
        "style": style,
        "prompt_sha": repair.digest(repair.request(case, style)),
    }


def _batch(model, tok, prompts):
    x = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        "cuda"
    )
    y = model.generate(
        **x,
        max_new_tokens=repair.CAP,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )[:, x.input_ids.shape[1] :]
    for ids in y.tolist():
        eos = tok.eos_token_id in ids
        if eos:
            ids = ids[: ids.index(tok.eos_token_id) + 1]
        yield {
            "text": tok.decode(ids, skip_special_tokens=True),
            "tokens": len(ids),
            "eos": eos,
        }


def run(arm, path=None, sha=None):
    meta = deployment(arm, sha)
    start = time.monotonic()
    state = checkpoint(arm, path, sha)
    import torch
    import transformers

    from .ms8_large import load

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in GPUS:
        raise RuntimeError("one T4 required")
    torch.manual_seed(SEED)

    def emit(**fields):
        print(json.dumps(fields, allow_nan=False), flush=True)

    with torch.no_grad():
        model, tok = load("C14")
        if state is not None:
            _install(model, meta["intervention"], state)
            del state
            probe = model(**tok("A short test", return_tensors="pt").to("cuda"))
            if not torch.isfinite(probe.logits).all():
                raise ValueError("nonfinite deployment")
            del probe
        pairs = panel()
        prompts = [
            tok.apply_chat_template(
                repair.messages(c, s), tokenize=False, add_generation_prompt=True
            )
            for c, s in pairs
        ]
        ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        torch.cuda.synchronize()
        emit(
            deployment=meta,
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            prompt_sha256=repair.digest(json.dumps(ids)),
            load_s=time.monotonic() - start,
            resident_bytes=torch.cuda.memory_allocated(),
            ready_peak_bytes=torch.cuda.max_memory_allocated(),
        )
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for i in range(0, len(pairs), BATCH):
            answers = _batch(model, tok, prompts[i : i + BATCH])
            for pair, answer in zip(pairs[i : i + BATCH], answers, strict=True):
                emit(**_identity(*pair), first=answer)
        torch.cuda.synchronize()
        emit(
            elapsed_s=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )


def _object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate field")
    return obj


def receipt(path, arm, sha=None, *, prompt_sha256=None):
    """Validate the whole private stream before WASI grading. Pin later arms to stock's token hash."""
    expected = deployment(arm, sha)
    pairs = panel()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) != len(pairs) + 2:
        raise ValueError("record count")
    head, *rows, foot = [json.loads(line, object_pairs_hook=_object) for line in lines]
    if (
        not isinstance(head, dict)
        or set(head)
        != {
            "deployment",
            "gpu",
            "torch",
            "cuda",
            "transformers",
            "prompt_sha256",
            "load_s",
            "resident_bytes",
            "ready_peak_bytes",
        }
        or json.dumps(head["deployment"], sort_keys=True)
        != json.dumps(expected, sort_keys=True)
        or head["gpu"] not in GPUS
        or any(
            not isinstance(head[k], str) or not head[k].strip()
            for k in ("torch", "cuda", "transformers")
        )
        or not isinstance(head["prompt_sha256"], str)
        or not re.fullmatch("[0-9a-f]{64}", head["prompt_sha256"])
        or (prompt_sha256 is not None and head["prompt_sha256"] != prompt_sha256)
        or not isinstance(foot, dict)
        or set(foot) != {"elapsed_s", "peak_bytes"}
    ):
        raise ValueError("metadata")
    for seconds in (head["load_s"], foot["elapsed_s"]):
        if (
            type(seconds) not in (int, float)
            or seconds <= 0
            or not math.isfinite(seconds)
        ):
            raise ValueError("timing")
    resident = head["resident_bytes"]
    if (
        type(resident) is not int
        or resident <= 0
        or any(
            type(peak) is not int or peak < resident
            for peak in (head["ready_peak_bytes"], foot["peak_bytes"])
        )
    ):
        raise ValueError("memory")
    for pair, row in zip(pairs, rows, strict=True):
        if not isinstance(row, dict) or "first" not in row:
            raise ValueError("row")
        first = row.pop("first")
        if row != _identity(*pair):
            raise ValueError("prompt order or identity")
        if (
            not isinstance(first, dict)
            or set(first) != {"text", "tokens", "eos"}
            or not isinstance(first["text"], str)
            or type(first["eos"]) is not bool
            or type(first["tokens"]) is not int
            or not 1 <= first["tokens"] <= repair.CAP
            or (not first["eos"] and first["tokens"] != repair.CAP)
        ):
            raise ValueError("answer")
        row["first"] = first

    # audit uses repair.verdict -> repair.parse -> WASI, never native imports.
    passed = {c.key for c, _ in pairs}
    for (case, _), row in zip(pairs, rows, strict=True):
        row["first"] = repair.audit(case, row["first"])
        if row["first"]["full"] != "pass":
            passed.discard(case.key)
    return {"header": head, "records": rows, "footer": foot, "both": sorted(passed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    run(args.arm, args.checkpoint, args.sha)
