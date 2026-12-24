"""S2D: compare passage-only readouts and native extractive QA. No weight updates."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts import probe_ms6_s2 as probe
from scripts.probe_ms6_s2c_writers import CASES

INPUTS = (
    Path(__file__).resolve().parents[1] / "reports/cognition/COG-EXP-020S2D-inputs.json"
)
ROUTES = {"mini": ["en"], "bne": ["es"], "mde": ["en", "es"]}
QUESTIONS = {
    "en": [
        "Where does {} live?",
        "What did {} order?",
        "What color is {}'s bike?",
        "Where did {} put the keys?",
        "On what day did {} arrive?",
        "What instrument does {} play?",
        "What animal did {} adopt?",
        "How did {} travel?",
    ],
    "es": [
        "¿Dónde vive {}?",
        "¿Qué pidió {}?",
        "¿De qué color es la bicicleta de {}?",
        "¿Dónde puso {} las llaves?",
        "¿Qué día llegó {}?",
        "¿Qué instrumento toca {}?",
        "¿Qué animal adoptó {}?",
        "¿Cómo viajó {}?",
    ],
}
VALUES = {
    "name": [
        "Zelvori",
        "Nurexa",
        "Talvero",
        "Jomiri",
        "Pelvuna",
        "Orixel",
        "Brenavi",
        "Lumaro",
        "Vesuli",
        "Qorena",
        "Sivaro",
        "Denuri",
        "Ravilo",
        "Tisena",
        "Beluno",
        "Yomira",
    ],
    "quantity": [
        "37",
        "82",
        "149",
        "263",
        "519",
        "406",
        "23",
        "97",
        "324",
        "181",
        "643",
        "705",
        "108",
        "956",
        "68",
        "45",
    ],
    "date": [
        "2031-04-18",
        "2028-06-23",
        "2042-02-16",
        "2017-03-19",
        "2023-07-26",
        "2035-11-21",
        "2016-08-13",
        "2024-09-27",
        "2006-12-30",
        "2007-05-15",
        "2021-01-20",
        "2033-10-25",
        "2011-11-11",
        "2032-04-17",
        "2041-03-21",
        "2027-07-08",
    ],
}
TEMPLATES = {
    "en": {
        "name": ("{} hired {}.", "Who did {} hire?"),
        "quantity": ("{} received {} bolts.", "How many bolts did {} receive?"),
        "date": ("{} signed on {}.", "When did {} sign?"),
    },
    "es": {
        "name": ("{} contrató a {}.", "¿A quién contrató {}?"),
        "quantity": ("{} recibió {} tornillos.", "¿Cuántos tornillos recibió {}?"),
        "date": ("{} firmó el {}.", "¿Cuándo firmó {}?"),
    },
}


def questions(lang):
    names = ("Ana", "Luis")
    for i, (template, a, b) in enumerate(CASES[lang]):
        for x, y in ((a, b), (b, a)):
            text = template.format(x, y, "").rsplit(". ", 1)[0] + "."
            for name, value in zip(names, (x, y), strict=True):
                yield "swap", i, QUESTIONS[lang][i].format(name), text, value
    for kind, values in VALUES.items():
        statement, question = TEMPLATES[lang][kind]
        for i in range(8):
            a, b = values[2 * i : 2 * i + 2]
            for x, y in ((a, b), (b, a)):
                for j, name in enumerate(names):
                    for missing in (False, True):
                        who = list(names)
                        if missing:
                            who[j] = "Rosa"
                        facts = " ".join(
                            statement.format(person, val)
                            for person, val in zip(who, (x, y), strict=True)
                        )
                        prefix = (
                            "Ana and Luis attended. "
                            if lang == "en"
                            else "Ana y Luis asistieron. "
                        )
                        yield (
                            kind,
                            i,
                            question.format(name),
                            prefix + facts,
                            None if missing else (x, y)[j],
                        )
    for task in ("agent", "reference"):
        for i, (text, spans, label) in enumerate(probe.panel(lang, task, True)):
            encoded = text.encode()

            def phrase(span, raw=encoded):
                return raw[slice(*span)].decode()

            verb = phrase(spans[0])
            if task == "agent":
                q = (
                    f"Who {verb} the other person?"
                    if lang == "en"
                    else f"¿Quién {verb} a la otra persona?"
                )
            else:
                q = f"Who {verb}?" if lang == "en" else f"¿Quién {verb}?"
            yield task, i // 3, q, text, phrase(spans[1 if label else 2])


def pool(hidden, offsets, text, marks):
    # Convert character offsets to the locked UTF-8 byte coordinates.
    prefix = [0]
    for ch in text:
        prefix.append(prefix[-1] + len(ch.encode()))
    features = []
    for span in marks:
        if span is None:
            features.append(torch.zeros_like(hidden[0]))
            continue
        ids = [
            i
            for i, (a, b) in enumerate(offsets)
            if a < b and prefix[a] < span[1] and prefix[b] > span[0]
        ]
        if not ids:
            raise ValueError("unmapped span")
        features.append(hidden[ids].mean(0))
    return torch.cat(features)


def decode(start, end, offsets, seq, text):
    ids = [
        i
        for i, (s, (a, b)) in enumerate(zip(seq, offsets, strict=True))
        if s == 1 and a < b
    ]
    score, i, j = max(
        (start[i] + end[j], -i, -j) for i in ids for j in ids if i <= j < i + 30
    )
    margin = score - start[0] - end[0]
    if not np.isfinite(margin):
        raise ValueError("bad margin")
    return text[offsets[-i][0] : offsets[-j][1]].strip(), margin


def summarize(rows, predictions):
    result = {}
    for (kind, i, _, _, gold), (span, margin) in zip(rows, predictions, strict=True):
        d = result.setdefault(
            kind,
            {
                "answered": 0,
                "exact": 0,
                "forced": 0,
                "removed": 0,
                "abstained": 0,
                "groups": {},
            },
        )
        if gold is None:
            ok = margin <= 0
            d["removed"] += 1
            d["abstained"] += int(ok)
        else:
            ok = margin > 0 and span == gold
            d["answered"] += 1
            d["exact"] += int(ok)
            d["forced"] += int(span == gold)
        d["groups"][i] = d["groups"].get(i, True) and bool(ok)
    for d in result.values():
        d["complete"] = sum(d.pop("groups").values())
    return result


def batch(rows):
    for n in range(0, len(rows), 16):
        yield rows[n : n + 16]


@torch.inference_mode()
def evaluate(model, tok, lang):
    scores = {}
    for task in probe.TASKS:
        fit = probe.panel(lang, task, False)
        rows = fit + probe.panel(lang, task, True)
        vectors = []
        for block in batch(rows):
            inputs = tok(
                [r[0] for r in block],
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = inputs.pop("offset_mapping").tolist()
            hidden = model.base_model(**inputs).last_hidden_state
            for h, off, (text, marks, _) in zip(hidden, offsets, block, strict=True):
                vectors.append(pool(h, off, text, marks))
        x = torch.stack(vectors).numpy()
        y = np.array([r[2] for r in rows])
        n = len(fit)
        scores[task] = {
            label: probe.score(x, y, n, shuffle)
            for label, shuffle in [("context", False), ("shuffled", True)]
        }
    rows = list(questions(lang))
    predictions = []
    for block in batch(rows):
        inputs = tok(
            [r[2] for r in block],
            [r[3] for r in block],
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = inputs.pop("offset_mapping").tolist()
        outputs = model(**inputs)
        for j, row in enumerate(block):
            predictions.append(
                decode(
                    outputs.start_logits[j].tolist(),
                    outputs.end_logits[j].tolist(),
                    offsets[j],
                    inputs.sequence_ids(j),
                    row[3],
                )
            )
    return {
        "probe": scores,
        "qa": summarize(rows, predictions),
        "predictions": predictions,
    }


def run(key, root):
    import transformers
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    t = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    files = json.loads(INPUTS.read_bytes())[key]["files"]
    d = root / key
    for filename, digest in files.items():
        if probe.sha(d / filename) != digest:
            raise ValueError("wrong file: " + filename)
    tok = AutoTokenizer.from_pretrained(
        d, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForQuestionAnswering.from_pretrained(
        d,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        attn_implementation="eager",
    )
    if (
        info.get("missing_keys")
        or info.get("mismatched_keys")
        or not tok.is_fast
        or tok.padding_side != "right"
    ):
        raise ValueError(str(info))
    model.eval().requires_grad_(False)
    result = {
        "model": key,
        "parameters": sum(p.numel() for p in model.parameters()),
        "panel": probe.panel_hash(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "sklearn": probe.sklearn.__version__,
        "numpy": np.__version__,
        "scipy": probe.scipy.__version__,
        "cpu": platform.machine(),
        "routes": {},
    }
    for lang in ROUTES[key]:
        result["routes"][lang] = evaluate(model, tok, lang)
    result["seconds"] = time.monotonic() - t
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=ROUTES)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run(args.key, args.root)
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
