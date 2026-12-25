"""COG-EXP-031: reuse the fixed two-module grading and generation contract."""

import argparse
import json
import sys
from pathlib import Path

from .ms8_code import digest
from .ms8_nf4 import assemble_nf4
from .ms8_repair import messages, panel, process, run
from .ms8_svd import factorize_middle

ARMS = {"C14": "C14CCC", "I14": "C14III", "ICI": "C14ICI", "SVD": "C14ICI"}


def prompt_fingerprint(tok):
    ids = []
    for c, s in panel():
        text = tok.apply_chat_template(
            messages(c, s), tokenize=False, add_generation_prompt=True
        )
        ids.append(tok(text, add_special_tokens=False)["input_ids"])
    return digest(json.dumps(ids))


def load(arm):
    import torch

    model, tok, meta = assemble_nf4(ARMS[arm])
    meta["arm"] = arm
    meta["first_prompt_sha256"] = prompt_fingerprint(tok)
    meta["assembly_peak_bytes"] = torch.cuda.max_memory_allocated()
    if arm == "SVD":
        meta["transform"] = factorize_middle(model)
        meta["parameters"] -= meta["transform"]["logical_parameters_saved"]
        meta["projections"] += 24
    model.eval()
    if not torch.isfinite(
        model(**tok("A short test", return_tensors="pt").to("cuda")).logits
    ).all():
        raise ValueError("nonfinite deployment probe")
    torch.cuda.synchronize()
    meta["resident_bytes"] = torch.cuda.memory_allocated()
    meta["ready_peak_bytes"] = torch.cuda.max_memory_allocated()
    print(
        "DEPLOYMENT " + json.dumps(meta, allow_nan=False), file=sys.stderr, flush=True
    )
    torch.cuda.reset_peak_memory_stats()
    return model, tok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--grade", type=Path)
    group.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.arm:
        run(args.arm, loader=load)
    else:
        process(args.grade or args.score, bool(args.grade), arms=ARMS)
