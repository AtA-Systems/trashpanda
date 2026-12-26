"""Held-out arithmetic generation for the MS8 middle adapter."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from .ms8_aime import MODELS, assemble
from .ms8_choice import paired
from .ms8_fit import example, load_core, plan, restore, setup

N = 256
CAP = 160
ARMS = ("III", "IIIA", "TIT", "TITA")
ADAPTER = "a3e4773b4e6a9fba13cc7ab8822d16b4c2ac50c17e66fd80475b5367cde60ff1"


def panel():
    rows = [example(43, i) for i in range(N)]
    questions = {q for q, _ in rows}
    if len(questions) != N or questions.intersection(
        example(42, i)[0] for i in range(64)
    ):
        raise ValueError("question overlap")
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def extract(text):
    matches = re.findall(r"(?im)^\s*Final:[ \t]*([0-9]{1,3})[ \t]*$", text)
    return int(matches[0]) if len(matches) == 1 else None


def run(arm, checkpoint):
    if arm not in ARMS or bool(checkpoint) != arm.endswith("A"):
        raise ValueError("checkpoint selection")
    torch = setup(42)
    import transformers

    start = time.monotonic()
    rows = panel()
    with torch.no_grad():
        if checkpoint:
            if restore(checkpoint, ADAPTER, plan("III"), arm[:3])["step"] != 64:
                raise ValueError("wrong update")
            model, _ = load_core(plan("III"), checkpoint, ADAPTER, arm[:3])
        else:
            model, _ = assemble(arm)
    repo, rev = MODELS["I"]
    tok = transformers.AutoTokenizer.from_pretrained(
        repo, revision=rev, padding_side="left"
    )
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q, _ in rows
    ]
    ids = tok(prompts, add_special_tokens=False)["input_ids"]

    def emit(**kw):
        print(json.dumps(kw), flush=True)

    emit(
        arm=arm,
        panel=digest(rows),
        inputs=digest(ids),
        adapter=ADAPTER if checkpoint else None,
        parameters=model.num_parameters(),
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        load_s=time.monotonic() - start,
    )
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, N, 8):
            batch = tok(
                prompts[i : i + 8],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=CAP,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for j, tokens in enumerate(output[:, batch.input_ids.shape[1] :].tolist()):
                eos = tok.eos_token_id in tokens
                if eos:
                    tokens = tokens[: tokens.index(tok.eos_token_id) + 1]
                text = tok.decode(tokens, skip_special_tokens=True)
                emit(
                    index=i + j,
                    prediction=extract(text),
                    tokens=len(tokens),
                    eos=eos,
                    exact=text.strip() == rows[i + j][1],
                )
    emit(
        inference_s=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def score(path):
    head, *items, foot = map(json.loads, path.read_text().splitlines())
    rows = panel()
    arm = head["arm"]
    adapted = arm.endswith("A")
    if (
        arm not in ARMS
        or head["panel"] != digest(rows)
        or head["adapter"] != (ADAPTER if adapted else None)
        or head["parameters"] != 4022468096 + adapted * 368640
        or head["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or not re.fullmatch("[0-9a-f]{64}", head["inputs"])
    ):
        raise ValueError("metadata")
    if len(items) != N or foot["inference_s"] <= 0 or foot["peak_bytes"] <= 0:
        raise ValueError("incomplete")
    hits = {}
    for i, r in enumerate(items):
        pred = r["prediction"]
        n = r["tokens"]
        if (
            r["index"] != i
            or (pred is not None and (type(pred) != int or not 0 <= pred <= 999))
            or type(n) != int
            or not 1 <= n <= CAP
            or type(r["eos"]) != bool
            or (not r["eos"] and n != CAP)
            or type(r["exact"]) != bool
        ):
            raise ValueError("prediction")
        hits[i] = int(pred == extract(rows[i][1]))
        if r["exact"] and not hits[i]:
            raise ValueError("inconsistent trace")
    return {
        "arm": arm,
        "inputs": head["inputs"],
        "correct": sum(hits.values()),
        "n": N,
        "invalid": sum(r["prediction"] is None for r in items),
        "capped": sum(not r["eos"] for r in items),
        "exact": sum(r["exact"] for r in items),
    }, hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--score", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--against", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.score:
        result, hits = score(args.score)
        for other in args.against:
            ref, base = score(other)
            if result["inputs"] != ref["inputs"]:
                raise ValueError("different prompts")
            result[ref["arm"]] = paired(hits, base)
        print(json.dumps(result))
    else:
        run(args.arm, args.checkpoint)
