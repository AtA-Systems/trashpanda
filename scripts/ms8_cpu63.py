"""CPU-only repair diagnostic. Read immutable weights, never execute completions here."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import ms8_compare57 as panel

STEP = 18432
STATE = "c452912d087930f10d0dd19a3eae4cf0cf53f3a3127505bde3834635ddaa752c"
WEIGHTS = "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"
PROMPTS = "9e8bfb38e55f1150f52e976862325af60890967a12df2f1b01c2e55b92701e52"
PARTS = (
    "a9ceb9e1bf823989f31bb9ec8ca282526bb3a4304e7ad171859f3eeb75680d5c",
    "8d6ec49420eb4c4ada62b6acb682b6671f0f06c8a3c60acf31ffab79e2b162d4",
    "7219671bc174faae3ff86bab45619744b25a8b71e219844775d80064ea301356",
    "53d785916df7e40d079350b69e59a5c8c1e067a576b49ee067d2a4bac54d0916",
)


def overlay(checkpoint, mask):
    from . import ms8_train62 as t

    ids = t.fixed.mask(mask)
    parts = [(checkpoint / f"part{i}.pt").read_bytes() for i in range(4)]
    if tuple(map(t.sha, parts)) != PARTS:
        raise ValueError("checkpoint bytes")
    state, _ = t.restore(parts, t.plan(), STEP, ids)
    if t.fingerprint(state) != STATE:
        raise ValueError("checkpoint state")
    result = {}
    pos = 0
    for (i, name, _), record in state["records"].items():
        value = record["value"]
        index = ids[pos : pos + len(value)] - i * t.MATRIX
        if index.min() < 0 or index.max() >= t.MATRIX:
            raise ValueError("index layout")
        result[name] = (index, value)
        pos += len(value)
    if pos != t.SIZE or len(result) != 72:
        raise ValueError("coordinates")
    return result


def project(x, weight, bias, edit):
    from torch.nn.functional import linear

    w = weight.float()
    if edit is not None:
        if w.data_ptr() == weight.data_ptr():
            w = w.clone()
        w.view(-1).index_copy_(0, *edit)
    return linear(x, w, bias)


def load(weights, tokenizer, edits):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    from .ms8_train62 import BASE

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("stock bytes")
    if (
        panel.sha((tokenizer / "config.json").read_bytes())
        != "b1e58593cd31852f7da5c2fc31ddf6135b9c066c0fd9177a4bbe95717083adff"
    ):
        raise ValueError("config")
    tok = AutoTokenizer.from_pretrained(
        tokenizer, local_files_only=True, padding_side="left"
    )
    cfg = Qwen2Config.from_pretrained(tokenizer, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    model.model.rotary_emb = Qwen2RotaryEmbedding(cfg)
    digest = hashlib.sha256()
    seen = set()
    with safe_open(weights, framework="pt", device="cpu") as f:
        for name, param in list(model.named_parameters()):
            w = f.get_tensor(name)
            if w.shape != param.shape or w.dtype != torch.bfloat16:
                raise ValueError(name)
            digest.update(name.encode())
            for chunk in w.flatten().split(2**22):
                digest.update(memoryview(chunk.float().numpy()))
            module, key = name.rsplit(".", 1)
            m = model.get_submodule(module)
            setattr(
                m,
                key,
                torch.nn.Parameter(
                    w if w.ndim == 2 else w.float(), requires_grad=False
                ),
            )
            if isinstance(m, torch.nn.Linear) and key == "weight":
                edit = edits.get(name)
                if edit is not None:
                    seen.add(name)
                m.forward = lambda x, op=m, e=edit: project(x, op.weight, op.bias, e)
    if digest.hexdigest() != BASE or seen != set(edits):
        raise ValueError("base or selection")
    emb = model.model.embed_tokens
    emb.forward = lambda x: torch.nn.functional.embedding(x, emb.weight).float()
    model.lm_head.weight = emb.weight

    def head(x):
        return torch.cat(
            [project(x, w, None, None) for w in emb.weight.split(8192)], dim=-1
        )

    model.lm_head.forward = head
    return model.eval(), tok


def generate(args):
    import torch
    import transformers

    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    edits = overlay(args.checkpoint, args.mask) if args.arm == "scalar" else {}
    model, tok = load(args.weights, args.tokenizer, edits)
    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for _, m in panel.fresh()
    ]
    inputs = tok(texts, add_special_tokens=False)["input_ids"]
    if (
        panel.sha(json.dumps(inputs).encode()) != PROMPTS
        or tok.eos_token_id != 151645
        or tok.pad_token_id != 151643
    ):
        raise ValueError("prompts")
    start = time.monotonic()
    with args.file.open("x") as stream, torch.inference_mode():
        print(
            json.dumps(
                {
                    "arm": args.arm,
                    "state": STATE if edits else None,
                    "inputs": PROMPTS,
                    "torch": str(torch.__version__),
                    "transformers": transformers.__version__,
                }
            ),
            file=stream,
            flush=True,
        )
        for i in range(0, len(texts), 8):
            x = tok(
                texts[i : i + 8],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
                return_token_type_ids=False,
            )
            y = model.generate(
                **x,
                max_new_tokens=768,
                eos_token_id=151645,
                pad_token_id=151643,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )[:, x.input_ids.shape[1] :]
            for tokens in y.tolist():
                if 151645 in tokens:
                    tokens = tokens[: tokens.index(151645) + 1]
                print(
                    json.dumps(
                        {
                            "tokens": tokens,
                            "text": tok.decode(tokens, skip_special_tokens=True),
                        }
                    ),
                    file=stream,
                    flush=True,
                )
            print(i + len(y), time.monotonic() - start, flush=True)
        print(json.dumps({"seconds": time.monotonic() - start}), file=stream)


def grade(arm, data):
    lines = data.splitlines()
    if len(lines) != 26:
        raise ValueError("incomplete")
    header, *rows, end = map(json.loads, lines)
    if (
        header
        != {
            "arm": arm,
            "state": STATE if arm == "scalar" else None,
            "inputs": PROMPTS,
            "torch": "2.15.0+cpu",
            "transformers": "5.27.0",
        }
        or not 0 < end["seconds"] < 7200
    ):
        raise ValueError("header or time")
    for r in rows:
        ids = r["tokens"]
        if (
            not 1 <= len(ids) <= 768
            or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
            or 151645 in ids[:-1]
            or (len(ids) < 768 and ids[-1] != 151645)
        ):
            raise ValueError("tokens")
    results = panel.repairs.grade([r["text"] for r in rows])
    for r, v in zip(rows, results, strict=True):
        if "unstable" in (v["public"], v["full"]):
            raise ValueError("unstable")
        v.update(
            tokens=len(r["tokens"]),
            eos=r["tokens"][-1] == 151645,
            token_sha256=panel.sha(json.dumps(r["tokens"]).encode()),
        )
    return {**header, **end, "private_sha256": panel.sha(data), "repairs": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["generate", "grade"])
    p.add_argument("arm", choices=["scalar", "stock"])
    p.add_argument("file", type=Path)
    for key in ["weights", "tokenizer", "checkpoint", "mask"]:
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.action == "generate":
        generate(args)
    else:
        print(
            json.dumps(
                grade(args.arm, args.file.read_bytes()), indent=2, allow_nan=False
            )
        )
