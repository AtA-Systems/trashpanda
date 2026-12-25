"""Paired maintenance probes. Keep generation transcripts private, evaluate inside WASI."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from .ms8_cases import cases, checks, package
from .ms8_code import digest, load
from .ms8_wasi import ASSETS, grade

ARMS = ("C7", "III", "TIT")
CAP = 1024


def panel():
    return [(case, style) for case in cases() for style in ("plain", "negative")]


def request(case, style):
    sources = "\n".join(
        f"{name}.py\n```python\n{source}\n```" for name, source in case.files.items()
    )
    return (
        f"Fix the following two Python modules. {getattr(case, style)}\n"
        "Keep module names and function signatures. Use only the Python standard library. "
        "Return exactly two fenced Python code blocks in the given order, each containing a complete replacement module. No tests or explanations.\n"
        f"{sources}\nPublic checks:\n{case.public}"
    )


def parse(case, text):
    body = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(
        r"^[ \t]*```(?:python3?|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t\r]*$",
        body,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if "<think>" in body or len(blocks) != 2 or any(not x.strip() for x in blocks):
        return None
    return dict(zip(case.files, blocks, strict=True))


def verdict(case, text, hidden=False):
    files = parse(case, text)
    if files is None:
        return "format"
    return grade(package(files), checks(case, hidden), "candidate", ASSETS)


def messages(case, style, previous=None):
    turns = [{"role": "user", "content": request(case, style)}]
    if previous:
        error = previous["public"]
        if error not in ("format", "assertion", "syntax", "runtime", "timeout"):
            raise ValueError("invalid feedback")
        turns.extend(
            [
                {"role": "assistant", "content": previous["text"]},
                {
                    "role": "user",
                    "content": f"The public check failed (category: {error}). Recheck the requirements and the public checks. Return both corrected modules in the original order as two fenced Python code blocks, without explanation.",
                },
            ]
        )
    return turns


def run(arm, loader=load):
    import torch
    import transformers

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)

    def emit(**kw):
        print(json.dumps(kw), flush=True)

    def generate(turns):
        prompts = [
            tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True)
            for t in turns
        ]
        x = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        y = model.generate(
            **x,
            max_new_tokens=CAP,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )[:, x.input_ids.shape[1] :]
        for tokens in y.tolist():
            eos = tok.eos_token_id in tokens
            if eos:
                tokens = tokens[: tokens.index(tok.eos_token_id) + 1]
            yield {
                "text": tok.decode(tokens, skip_special_tokens=True),
                "tokens": len(tokens),
                "eos": eos,
            }

    start = time.monotonic()
    with torch.no_grad():
        model, tok = loader(arm)
        emit(
            arm=arm,
            seed=42,
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            load_s=time.monotonic() - start,
        )
        start = time.monotonic()
        pairs = panel()
        for i in range(0, len(pairs), 4):
            batch = pairs[i : i + 4]
            first = list(generate([messages(c, s) for c, s in batch]))
            retry = []
            for (c, s), r in zip(batch, first, strict=True):
                r["public"] = verdict(c, r["text"])
                if r["public"] != "pass":
                    retry.append(messages(c, s, r))
            repairs = iter(list(generate(retry)) if retry else [])
            for (c, s), r in zip(batch, first, strict=True):
                second = None if r["public"] == "pass" else next(repairs)
                emit(
                    key=c.key,
                    style=s,
                    prompt_sha=digest(request(c, s)),
                    first=r,
                    repair=second,
                )
        emit(
            peak_bytes=torch.cuda.max_memory_allocated(),
            elapsed_s=time.monotonic() - start,
        )


def audit(case, record):
    text = record["text"]
    pub = verdict(case, text)
    if (
        not isinstance(record["eos"], bool)
        or type(record["tokens"]) != int
        or not 1 <= record["tokens"] <= CAP
        or (not record["eos"] and record["tokens"] != CAP)
    ):
        raise ValueError("tokens")
    return {
        "sha256": digest(text),
        "tokens": record["tokens"],
        "eos": record["eos"],
        "public": pub,
        "full": verdict(case, text, True) if pub == "pass" else pub,
    }


def discordance(records, repaired):
    counts = Counter()
    for plain, negative in zip(records[::2], records[1::2], strict=True):
        passed = []
        for row in (plain, negative):
            attempt = (row["repair"] or row["first"]) if repaired else row["first"]
            passed.append(attempt["full"] == "pass")
        counts[
            ("neither", "negative_only", "plain_only", "both")[
                2 * passed[0] + passed[1]
            ]
        ] += 1
    return counts


def process(path, private, arms=ARMS):
    head, *records, foot = map(json.loads, path.read_text().splitlines())
    if (
        set(head) != {"arm", "seed", "gpu", "torch", "transformers", "cuda", "load_s"}
        or head["arm"] not in arms
        or head["seed"] != 42
        or head["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or set(foot) != {"peak_bytes", "elapsed_s"}
        or foot["peak_bytes"] <= 0
        or foot["elapsed_s"] <= 0
    ):
        raise ValueError("metadata")
    output = [head]
    counts = {s: Counter() for s in ("plain", "negative")}
    for (case, style), r in zip(panel(), records, strict=True):
        if (r["key"], r["style"], r["prompt_sha"]) != (
            case.key,
            style,
            digest(request(case, style)),
        ):
            raise ValueError("prompt mismatch")
        if set(r) != {"key", "style", "prompt_sha", "first", "repair"}:
            raise ValueError("record fields")
        first = r["first"]
        second = r["repair"]
        if (second is None) != (first["public"] == "pass"):
            raise ValueError("unexpected repair")
        if private:
            first = audit(case, first)
            if first["public"] != r["first"]["public"]:
                raise ValueError("public verdict mismatch")
            if second is not None:
                second = audit(case, second)
        for item in [first] + ([second] if second is not None else []):
            if set(item) != {
                "sha256",
                "tokens",
                "eos",
                "public",
                "full",
            } or not re.fullmatch("[a-f0-9]{64}", item["sha256"]):
                raise ValueError("invalid receipt")
            allowed = {"pass", "format", "assertion", "syntax", "runtime", "timeout"}
            if (
                item["public"] not in allowed
                or item["full"] not in allowed
                or (item["public"] != "pass" and item["full"] != item["public"])
                or (item["public"] == "pass" and item["full"] == "format")
                or type(item["eos"]) is not bool
                or type(item["tokens"]) is not int
                or not 1 <= item["tokens"] <= CAP
                or (not item["eos"] and item["tokens"] != CAP)
            ):
                raise ValueError("inconsistent verdict")
        output.append(
            {
                "key": case.key,
                "style": style,
                "prompt_sha": r["prompt_sha"],
                "first": first,
                "repair": second,
            }
        )
        counts[style].update(
            {
                "first": int(first["full"] == "pass"),
                "public": int(first["public"] == "pass"),
                "repairs": int(second is not None),
                "hidden_failure": int(
                    first["public"] == "pass" and first["full"] != "pass"
                ),
                "format": int(first["public"] == "format"),
                "capped": int(not first["eos"]),
                "recovered": int(second is not None and second["full"] == "pass"),
                "final": int((second or first)["full"] == "pass"),
            }
        )
    output.append(foot)
    if private:
        for row in output:
            print(json.dumps(row))
    else:
        print(
            json.dumps(
                {
                    "arm": head["arm"],
                    "counts": counts,
                    "paired_first": discordance(records, False),
                    "paired_final": discordance(records, True),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--grade", type=Path)
    group.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.arm:
        run(args.arm)
    else:
        process(args.grade or args.score, bool(args.grade))
