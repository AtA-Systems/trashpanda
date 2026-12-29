"""Stock 0.5B paired precision screen. Private generation, controller-only WASI grading."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from . import ms8_code as he
from . import ms8_dosegen as gen
from . import ms8_holdout as holdout
from . import ms8_repair as repair

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
SIZE = 494032768
INPUTS = (
    "f7fc42e0b898bc7078dd8f991ea12fd786477d65085430fae169eff7860c056e",
    "6036f01bc268ba563335fbb3718d27b82faac72d2c3e5151f4dad04e5384c73b",
)
BATCH = 16
ARMS = ("fp32", "nf4")


def spec(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    return {
        "model": MODEL,
        "revision": REV,
        "parameters": SIZE,
        "arm": arm,
        "compute": "float32",
        "quantized": 168 if arm == "nf4" else 0,
        "seed": 42,
        "batch": BATCH,
        "caps": [he.CAP, repair.CAP],
        "dataset": he.SHA,
        "inputs": list(INPUTS),
    }


def load(arm):
    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    expected = spec(arm)
    kwargs = {}
    if arm == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
        )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REV,
            dtype=torch.float32,
            device_map={"": 0},
            attn_implementation="sdpa",
            **kwargs,
        )
        .eval()
        .requires_grad_(False)
    )
    packed = {
        n + ".weight": m
        for n, m in model.named_modules()
        if isinstance(m, bnb.nn.Linear4bit)
    }
    if (
        len(packed) != expected["quantized"]
        or model.lm_head.weight is not model.model.embed_tokens.weight
    ):
        raise ValueError("projection or tie")
    total = 0
    for name, w in model.named_parameters():
        if w.device.type != "cuda":
            raise ValueError("offload")
        if name in packed:
            m = packed[name]
            q = w.quant_state
            if (
                w.dtype != torch.uint8
                or q.quant_type != "nf4"
                or q.nested
                or m.compute_dtype != torch.float32
            ):
                raise ValueError("quantization")
            total += m.out_features * m.in_features
        else:
            if w.dtype != torch.float32:
                raise ValueError("precision")
            total += w.numel()
    if total != SIZE:
        raise ValueError("parameters")
    return model, tok


def panels(items):
    return [
        [
            ({"task_id": row["task_id"]}, [{"role": "user", "content": he.prompt(row)}])
            for row in items
        ],
        [(gen._identity(c, s), repair.messages(c, s)) for c, s in holdout.panel()],
    ]


def prompts(tok, groups):
    result = []
    for group, pin in zip(groups, INPUTS, strict=True):
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for _, m in group
        ]
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        if he.digest(json.dumps(ids)) != pin:
            raise ValueError("input drift")
        result.append(texts)
    return result


def generate(arm):
    import bitsandbytes
    import torch
    import transformers

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() not in gen.GPUS:
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    groups = panels(he.items())
    emit = lambda **kw: print(json.dumps(kw, allow_nan=False), flush=True)
    with torch.no_grad():
        start = time.monotonic()
        model, tok = load(arm)
        texts = prompts(tok, groups)
        torch.cuda.synchronize()
        emit(
            plan=spec(arm),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            bnb=bitsandbytes.__version__,
            load_s=time.monotonic() - start,
            resident=torch.cuda.memory_allocated(),
            load_peak=torch.cuda.max_memory_allocated(),
        )
        for group, inputs, cap in zip(groups, texts, spec(arm)["caps"], strict=True):
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for i in range(0, len(inputs), BATCH):
                x = tok(
                    inputs[i : i + BATCH],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                y = model.generate(
                    **x,
                    max_new_tokens=cap,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                    do_sample=False,
                    temperature=None,
                    top_k=None,
                    top_p=None,
                )[:, x.input_ids.shape[1] :]
                for (identity, _), ids in zip(
                    group[i : i + BATCH], y.tolist(), strict=True
                ):
                    eos = tok.eos_token_id in ids
                    if eos:
                        ids = ids[: ids.index(tok.eos_token_id) + 1]
                    emit(
                        identity=identity,
                        text=tok.decode(ids, skip_special_tokens=True),
                        tokens=len(ids),
                        eos=eos,
                    )
                del x, y
            emit(
                seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated()
            )


def validate(data, arm, groups):
    lines = data.decode().splitlines()
    if len(lines) != 215:
        raise ValueError("record count")
    records = iter(json.loads(l, object_pairs_hook=gen._object) for l in lines)
    h = next(records)

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    if (
        set(h)
        != {
            "plan",
            "gpu",
            "torch",
            "cuda",
            "transformers",
            "bnb",
            "load_s",
            "resident",
            "load_peak",
        }
        or h["plan"] != spec(arm)
        or h["gpu"] not in gen.GPUS
        or h["transformers"] != "4.57.6"
        or h["bnb"] != "0.49.2"
        or not all(positive(h[k]) for k in ("resident", "load_peak", "load_s"))
        or h["load_peak"] < h["resident"]
    ):
        raise ValueError("header")
    result = []
    for group, n, cap in zip(groups, (164, 48), spec(arm)["caps"], strict=True):
        if len(group) != n:
            raise ValueError("panel")
        rows = []
        for identity, _ in group:
            r = next(records)
            if (
                set(r) != {"identity", "tokens", "eos", "text"}
                or r.pop("identity") != identity
                or type(r["eos"]) is not bool
                or type(r["tokens"]) is not int
                or not 1 <= r["tokens"] <= cap
                or (not r["eos"] and r["tokens"] != cap)
                or not isinstance(r["text"], str)
            ):
                raise ValueError("answer")
            rows.append(r)
        f = next(records)
        if (
            set(f) != {"seconds", "peak"}
            or not positive(f["seconds"])
            or not positive(f["peak"])
            or f["peak"] < h["resident"]
        ):
            raise ValueError("timing")
        result.append((rows, f))
    return h, result


def grade(data, arm, items):
    groups = panels(items)
    header, ((answers, timing), (repairs, elapsed)) = validate(data, arm, groups)
    code = []
    for r, row in zip(answers, items, strict=True):
        text = r.pop("text")
        source = he.extract(text, row)
        verdict = he.grade(source, row["test"], row["entry_point"], he.ASSETS)
        code.append(
            {
                **r,
                "task_id": row["task_id"],
                "sha256": he.digest(text),
                "source_sha256": he.digest(source),
                "verdict": verdict,
            }
        )
    cases = [
        {**gen._identity(c, s), "first": repair.audit(c, r)}
        for (c, s), r in zip(holdout.panel(), repairs, strict=True)
    ]
    both = [
        x["key"]
        for x, y in zip(cases[::2], cases[1::2], strict=True)
        if x["first"]["full"] == y["first"]["full"] == "pass"
    ]
    return {
        "header": header,
        "private_sha256": hashlib.sha256(data).hexdigest(),
        "humaneval": code,
        "code_timing": timing,
        "passed": sum(r["verdict"] == "pass" for r in code),
        "maintenance": cases,
        "maintenance_timing": elapsed,
        "both": both,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--grade", type=Path)
    a = p.parse_args()
    if a.grade:
        items = he.items()
        data = a.grade.read_bytes()
        out = grade(data, a.arm, items)
        if out != grade(data, a.arm, items):
            raise ValueError("replay")
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        generate(a.arm)
