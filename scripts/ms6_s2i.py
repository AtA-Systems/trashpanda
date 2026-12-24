"""DensePhrases supplied-passage screen. Local weights, no index or model code."""

import argparse
import hashlib
import json
import math
import platform
import resource
import time
from pathlib import Path

import torch

from scripts import ms6_s2e as e
from scripts import ms6_s2f as f
from scripts import ms6_s2h as h

PINS = e.PINS.with_name("COG-EXP-020S2I-inputs.json")
REPORT = e.PINS.with_name("COG-EXP-020S2I.json")
LIMIT = 10
ENCODERS = ("phrase_encoder", "query_start_encoder", "query_end_encoder")


def cases():
    for wording, form in [("new", e.questions), ("familiar", f.familiar)]:
        for task in ("quantity", "date"):
            for i in range(e.FIT, e.FIT + e.TEST):
                for variant in e.VARIANTS[:3]:
                    text, opts, answers = e.passage("en", task, i, variant)
                    for q, answer in zip(form("en", task, i), answers, strict=True):
                        yield (
                            wording,
                            task,
                            i,
                            q,
                            [text],
                            answer,
                            next(x for x in opts if x != answer),
                        )
        for i, (docs, qs) in enumerate(h.panel("en"), e.FIT):
            for j, q in enumerate(qs[wording]):
                answer = (
                    str(100 + i)
                    if j % 2 == 0
                    else f"2041-{1 + i % 12:02d}-{1 + i % 27:02d}"
                )
                side = (0, 1, 1, 0)[j]
                for offset in (6, 8):
                    yield (
                        wording,
                        "swap",
                        i,
                        q,
                        [docs[offset + side], docs[offset + 1 - side]],
                        answer,
                        None,
                    )


def panel_hash():
    return hashlib.sha256(json.dumps(list(cases())).encode()).hexdigest()


def decode(text, offsets, start, end):
    score, a, b = max(
        (start[i] + end[j], -i, -j)
        for i in range(len(offsets))
        for j in range(i, min(i + LIMIT, len(offsets)))
    )
    if not math.isfinite(score):
        raise ValueError("nonfinite score")
    return [text[offsets[-a][0] : offsets[-b][1]], score]


@torch.inference_mode()
def encode(root, state, tok, key, texts):
    from transformers import BertConfig, BertModel

    config = BertConfig.from_json_file(str(root / "config.json"))
    config._attn_implementation = "eager"
    model = BertModel(config)
    weights = {
        k.removeprefix(key + "."): v
        for k, v in state.items()
        if k.startswith(key + ".")
    }
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval().requires_grad_(False)
    is_doc = key == ENCODERS[0]
    result = {}
    for i in range(0, len(texts), 16):
        block = texts[i : i + 16]
        inputs = tok(
            [s if is_doc else s.removesuffix("?") for s in block],
            padding=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets = inputs.pop("offset_mapping")
        hidden = model(**inputs).last_hidden_state
        if not torch.isfinite(hidden).all():
            raise ValueError("nonfinite embeddings")
        for text, off, row in zip(block, offsets, hidden, strict=True):
            keep = off[:, 1] > off[:, 0]
            result[text] = (row[keep], off[keep].tolist()) if is_doc else row[0].clone()
    return result


def summary(rows):
    out = {}
    for wording in ("new", "familiar"):
        for task in ("quantity", "date", "swap"):
            data = [
                (case, p)
                for case, p in zip(cases(), rows, strict=True)
                if case[:2] == (wording, task)
            ]
            families = {}
            strict = {}
            same = wrong = exact = support = ties = 0
            for j, ((_, _, i, _, texts, gold, other), pred) in enumerate(data):
                for text, (span, score) in zip(texts, pred, strict=True):
                    if not span or span not in text or not math.isfinite(score):
                        raise ValueError("invalid span")
                hit = pred[0][0] == gold
                exact += hit
                wrong += pred[0][0] == other
                if task == "swap":
                    win = pred[0][1] > pred[1][1]
                    ties += pred[0][1] == pred[1][1]
                    support += win
                    families[i] = families.get(i, True) and win
                    strict[i] = strict.get(i, True) and win and hit
                else:
                    families[i] = families.get(i, True) and hit
                    if j % 2:
                        same += pred[0][0] == data[j - 1][1][0][0]
            out[wording + "-" + task] = {
                "exact": exact,
                "families": sum(families.values()),
            }
            out[wording + "-" + task].update(
                {"support": support, "ties": ties, "joint": sum(strict.values())}
                if task == "swap"
                else {"other": wrong, "same": same}
            )
    return out


def verify(result):
    if result["panel"] != panel_hash() or result["metrics"] != summary(
        result["predictions"]
    ):
        raise ValueError("receipt mismatch")
    if not 0 < result["seconds"] < 1800:
        raise ValueError("duration")
    print(result["metrics"])


@torch.inference_mode()
def run(root, out):
    import transformers

    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(11)
    for pin in json.loads(PINS.read_bytes()).values():
        for name, sha in pin["files"].items():
            if e.digest(root / name) != sha:
                raise ValueError("input mismatch: " + name)
    tok = transformers.BertTokenizer(vocab=str(root / "vocab.txt"), do_lower_case=False)
    if (
        len(tok) != 28996
        or not tok.is_fast
        or tok("Alice")["input_ids"] != [101, 4953, 102]
    ):
        raise ValueError("vocabulary mismatch")
    state = torch.load(
        root / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    if {k.split(".")[0] for k in state} != {*ENCODERS, "filter_linear"}:
        raise ValueError("checkpoint modules")
    texts = list(dict.fromkeys(t for case in cases() for t in case[4]))
    docs = encode(root, state, tok, ENCODERS[0], texts)
    print("passages sealed", len(docs), flush=True)
    questions = list(dict.fromkeys(c[3] for c in cases()))
    starts, ends = [encode(root, state, tok, key, questions) for key in ENCODERS[1:]]

    def predict(text, q):
        hidden, offsets = docs[text]
        return decode(
            text, offsets, (hidden @ starts[q]).tolist(), (hidden @ ends[q]).tolist()
        )

    predictions = [[predict(t, c[3]) for t in c[4]] for c in cases()]
    result = {
        "panel": panel_hash(),
        "predictions": predictions,
        "metrics": summary(predictions),
        "passages": len(docs),
        "questions": len(questions),
        "passage_tokens": sum(len(x[1]) for x in docs.values()),
        "parameters": sum(v.numel() for v in state.values()),
        "seconds": time.monotonic() - start,
        "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cpu": platform.machine(),
    }
    verify(result)
    e.save(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, nargs=2)
    args = p.parse_args()
    if args.run:
        run(*args.run)
    else:
        verify(json.loads(REPORT.read_bytes()))
