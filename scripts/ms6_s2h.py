"""MS6 S2H: independent query/document scoring, not open QA or search."""

import argparse
import hashlib
import json
import math
import platform
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import ms6_s2e as e
from scripts import ms6_s2f as f

PINS = e.PINS.with_name("COG-EXP-020S2H-inputs.json")
REPORT = e.PINS.with_name("COG-EXP-020S2H.json")
MODELS = ("lex", "e5", "col", "mde")


def panel(lang):
    for i in range(e.FIT, e.FIT + e.TEST):
        names = [e.nonce(2 * i + j) for j in range(2)]
        n = 100 + i
        date = f"2041-{1 + i % 12:02d}-{1 + i % 27:02d}"
        atomic = []
        for x in names:
            atomic.extend(
                [f"{x} recibió {n} tornillos.", f"{x} firmó el {date}."]
                if lang == "es"
                else [f"{x} received {n} bolts.", f"{x} signed on {date}."]
            )
        joint = [
            " ".join([atomic[j], atomic[k]])
            for j, k in ((0, 3), (2, 1), (3, 0), (1, 2))
        ]
        queries = {}
        for w, form in [("familiar", f.familiar), ("new", e.questions)]:
            queries[w] = [
                form(lang, t, i)[j] for j in range(2) for t in ("quantity", "date")
            ]
        queries["name"] = [x for x in names for _ in range(2)]
        queries["predicate"] = (
            ["¿Cuántos tornillos se recibieron?", "¿Cuándo se firmó?"] * 2
            if lang == "es"
            else ["How many bolts were received?", "When was it signed?"] * 2
        )
        yield names + atomic + joint, queries


def load(key, root):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    for fn, sha in json.loads(PINS.read_bytes())[key]["files"].items():
        if e.digest(root / fn) != sha:
            raise ValueError(fn)
    if key == "mde":
        model, tok = e.load(root)
        return model.base_model, tok, None
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModel.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if (
        set(info["missing_keys"]) - {"pooler.dense.weight", "pooler.dense.bias"}
        or info.get("mismatched_keys")
        or set(info.get("unexpected_keys", [])) - {"embeddings.position_ids"}
    ):
        raise ValueError(str(info))
    proj = None
    if key == "col":
        proj = load_file(root / "1_Dense/model.safetensors")["linear.weight"]
        if proj.shape != (128, 384):
            raise ValueError("wrong projection")
    return model.eval().requires_grad_(False), tok, proj


def col_inputs(tok, texts, query):
    marker = tok.convert_tokens_to_ids("[Q] " if query else "[D] ")
    if marker != (30522 if query else 30523):
        raise ValueError("wrong prefix")
    batch = tok(
        texts,
        padding="max_length" if query else True,
        max_length=31 if query else None,
        return_tensors="pt",
    )
    for k, x in batch.items():
        v = {"input_ids": marker, "attention_mask": 1, "token_type_ids": 0}[k]
        batch[k] = torch.cat((x[:, :1], torch.full_like(x[:, :1], v), x[:, 1:]), dim=1)
    if batch.input_ids.shape[1] > (32 if query else 300):
        raise ValueError("overlength")
    if query:
        batch.input_ids.masked_fill_(batch.attention_mask == 0, tok.mask_token_id)
    return batch


@torch.inference_mode()
def encode(key, loaded, texts, query, root):
    if key == "lex":
        return {s: set(re.findall(r"\w+", s.casefold())) for s in texts}
    model, tok, proj = loaded
    result = {}
    if key == "col":
        punctuation = json.loads(
            (root / "config_sentence_transformers.json").read_bytes()
        )["skiplist_words"]
        skip = torch.tensor(
            [tok.encode(x, add_special_tokens=False)[0] for x in punctuation]
        )
    for j in range(0, len(texts), 16):
        block = texts[j : j + 16]
        if key == "col":
            inputs = col_inputs(tok, block, query)
        else:
            prefix = ("query: " if query else "passage: ") if key == "e5" else ""
            inputs = tok(
                [prefix + x for x in block],
                padding=True,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            specials = inputs.pop("special_tokens_mask")
        h = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.bool()
        if key == "col":
            h = F.linear(h, proj)
            mask = (
                torch.ones_like(mask)
                if query
                else mask & ~torch.isin(inputs.input_ids, skip)
            )
        elif key == "mde":
            mask = mask & ~specials.bool()
        for s, v, m in zip(block, h, mask, strict=True):
            x = v[m]
            x = x if key == "col" else x.mean(0, keepdim=True)
            if not len(x) or not torch.isfinite(x).all():
                raise ValueError("invalid vectors")
            result[s] = F.normalize(x, dim=-1)
    return result


def similarity(q, d):
    if isinstance(q, set):
        return len(q & d)
    return float((q @ d.T).max(1).values.sum())


def route(key, loaded, lang, root):
    rows = list(panel(lang))
    docs = encode(
        key, loaded, list(dict.fromkeys(x for d, _ in rows for x in d)), False, root
    )
    queries = encode(
        key,
        loaded,
        list(
            dict.fromkeys(x for _, qs in rows for group in qs.values() for x in group)
        ),
        True,
        root,
    )
    banks = [n for d, _ in rows for n in d[:2]]
    scores = []
    for d, qs in rows:
        scores.append(
            {
                w: [
                    [similarity(queries[q], docs[x]) for x in banks + d[2:]]
                    for q in group
                ]
                for w, group in qs.items()
            }
        )

    def size(items):
        return (
            sum(x.numel() * x.element_size() for x in items.values())
            if key != "lex"
            else 0
        )

    return {
        "scores": scores,
        "doc_bytes": size(docs),
        "query_bytes": size(queries),
        "documents": len(docs),
        "queries": len(queries),
        "panel": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
    }


def metrics(rows, w):
    if len(rows) != 16:
        raise ValueError("family count")
    result = {
        "name32": 0,
        "atomic": 0,
        "same_name": 0,
        "same_property": 0,
        "swap": 0,
        "first": 0,
        "reverse": 0,
        "both": 0,
        "ties": 0,
        "mean_margin": 0.0,
    }
    for i, row in enumerate(rows):
        if len(row[w]) != 4:
            raise ValueError("questions")
        wins = [True, True]
        for j, x in enumerate(row[w]):
            if len(x) != 40 or not all(map(math.isfinite, x)):
                raise ValueError("score vector")
            target = 2 * i + j // 2
            names = x[:32]
            atomic = x[32:36]
            result["name32"] += names[target] > max(
                names[:target] + names[target + 1 :]
            )
            result["atomic"] += atomic[j] > max(atomic[:j] + atomic[j + 1 :])
            result["same_name"] += atomic[j] > atomic[j ^ 1]
            result["same_property"] += atomic[j] > atomic[j ^ 2]
            side = (j // 2) ^ (j % 2)
            for k in range(2):
                a = 36 + 2 * k
                margin = x[a + side] - x[a + 1 - side]
                result["swap"] += margin > 0
                result["ties"] += margin == 0
                result["mean_margin"] += margin / 128
                wins[k] &= margin > 0
        result["first"] += wins[0]
        result["reverse"] += wins[1]
        result["both"] += all(wins)
    return result


def check(data):
    for key in MODELS:
        for lang in e.LANGS:
            r = data[key][lang]
            if (
                r["panel"]
                != hashlib.sha256(json.dumps(list(panel(lang))).encode()).hexdigest()
            ):
                raise ValueError("panel drift")
            for w in ("familiar", "new", "name", "predicate"):
                print(key, lang, w, *metrics(r["scores"], w).values())


def run(root, mde, out):
    import transformers

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = {
        "start": time.time(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "cpu": platform.machine(),
    }
    out.mkdir(exist_ok=False)
    for key in MODELS:
        start = time.monotonic()
        path = mde if key == "mde" else root / key
        loaded = load(key, path) if key != "lex" else None
        r = {lang: route(key, loaded, lang, path) for lang in e.LANGS}
        r["seconds"] = time.monotonic() - start
        data[key] = r
        e.save(out / f"{key}.json", r)
        del loaded
        print(key, "complete", flush=True)
    data["end"] = time.time()
    check(data)
    e.save(out / "receipt.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=3, type=Path)
    args = p.parse_args()
    if args.run:
        run(*args.run)
    else:
        check(json.loads(REPORT.read_bytes()))
