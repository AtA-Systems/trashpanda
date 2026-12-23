"""Quick constructed S2 diagnostic, NOT the native-speaker assessment.

PYTHONPATH=src python -m scripts.probe_ms6_s2 CHECKPOINT_DIR OUTPUT.json
Requires the pinned reader-{en,es}-{11,23,47}-fresh-{0,610}.pt files.
Never use these constructed prompts as held-out evidence for a later study.
"""

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.train_ms6_s2 import Backbone, layout
from trashpanda.cognition.s2_checkpoint import Run, sha

NAMES = [
    ("Ana Eva Mia Lia Zoe Ada Lea Ina", "Leo Max Tom Sam Ben Ian Roy Noe"),
    ("Sara Rosa Lola Mara Vera Nina", "Hugo Luis Raul Ivan Omar Alan"),
]
TASKS = ("agent", "negation", "reference")


def mark(text, label):
    # Exactly one predicate, optionally two candidate mentions, indexed in UTF-8.
    raw = b""
    spans = [None] * 3
    last = 0
    for m in re.finditer(r"([012])\[([^\]]+)\]", text):
        raw += text[last : m.start()].encode()
        a = len(raw)
        raw += m[2].encode()
        last = m.end()
        spans[int(m[1])] = (a, len(raw))
    raw += text[last:].encode()
    return (raw.decode(), spans, int(label))


def panel(lang, task, test):
    """Triples: original, opposite, stable rewording. 1 means first mention or affirmed."""
    female, male = [v.split() for v in NAMES[int(test)]]
    rows = []
    for i, f in enumerate(female):
        for j, m in enumerate(male):
            first_female = (i + j) % 2 == 0
            a, b = (f, m) if first_female else (m, f)
            # Independent of gender order; balanced over both panels.
            base = i % 2 == 0
            for label, para in [(base, False), (not base, False), (base, True)]:
                agent, patient = (a, b) if label else (b, a)
                if lang == "en":
                    head = f"1[{a}] and 2[{b}] " + (
                        "met at noon. " if test else "met on Monday. "
                    )
                    if task == "agent":
                        verb = ("called", "helped", "thanked", "invited")[
                            int(test) * 2 + j % 2
                        ]
                        body = (
                            f"{patient} was 0[{verb}] by {agent}."
                            if para
                            else f"{agent} 0[{verb}] {patient}."
                        )
                    elif task == "negation":
                        noun, adj = (
                            ("gate", "open"),
                            ("room", "empty"),
                            ("radio", "silent"),
                            ("road", "clear"),
                        )[int(test) * 2 + j % 2]
                        head = f"{a} spoke to {b}. "
                        cue = "now" if label else "not"
                        body = (
                            f"At present the {noun} is " if para else f"The {noun} is "
                        ) + f"{cue} 0[{adj}]."
                    else:
                        pronoun = "She" if label == first_female else "He"
                        verb = ("laughed", "smiled", "waved", "nodded")[
                            int(test) * 2 + j % 2
                        ]
                        body = f"{pronoun} " + ("then " if para else "") + f"0[{verb}]."
                else:
                    head = f"1[{a}] y 2[{b}] " + (
                        "se vieron al mediodía. " if test else "se vieron el lunes. "
                    )
                    if task == "agent":
                        verb = ("llamó", "ayudó", "saludó", "invitó")[
                            int(test) * 2 + j % 2
                        ]
                        body = (
                            f"A {patient} "
                            + ("la" if patient == f else "lo")
                            + f" 0[{verb}] {agent}."
                            if para
                            else f"{agent} 0[{verb}] a {patient}."
                        )
                    elif task == "negation":
                        noun, adj = (
                            ("la puerta", "abierta"),
                            ("la sala", "vacía"),
                            ("la radio", "apagada"),
                            ("la calle", "libre"),
                        )[int(test) * 2 + j % 2]
                        head = f"{a} habló con {b}. "
                        cue = "ya" if label else "no"
                        body = (
                            f"En este momento {noun}" if para else noun.capitalize()
                        ) + f" {cue} está 0[{adj}]."
                    else:
                        pronoun = "Ella" if label == first_female else "Él"
                        verb = ("rió", "sonrió", "saludó", "asintió")[
                            int(test) * 2 + j % 2
                        ]
                        body = (
                            f"{pronoun} "
                            + ("entonces " if para else "")
                            + f"0[{verb}]."
                        )
                rows.append(mark(head + body, label))
    return rows


def panel_hash():
    data = [
        panel(lang, task, test)
        for lang in ("en", "es")
        for task in TASKS
        for test in (False, True)
    ]
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def pack(rows):
    ids = []
    pos = []
    spans = []
    cursor = 512
    for text, marks, _ in rows:
        data = text.encode()
        if len(data) > 512:
            raise ValueError("overlong prompt")
        if cursor + len(data) > 512:
            ids.append(torch.zeros(512, dtype=torch.long))
            pos.append(torch.zeros(512, dtype=torch.long))
            cursor = 0
        ids[-1][cursor : cursor + len(data)] = torch.tensor(list(data))
        pos[-1][cursor : cursor + len(data)] = torch.arange(len(data))
        spans.append(
            [
                (len(ids) - 1, cursor + a, cursor + b) if mark else None
                for mark in marks
                for a, b in [mark or (0, 0)]
            ]
        )
        cursor += len(data)
    return torch.stack(ids), torch.stack(pos), spans


@torch.inference_mode()
def features(model, rows):
    ids, pos, marks = pack(rows)
    states = []
    with sdpa_kernel(SDPBackend.MATH):
        for x, p in zip(ids.split(4), pos.split(4), strict=True):
            mask = layout(p, False)
            cos, sin = model.cos[p][:, None], model.sin[p][:, None]
            h = model.embed(x)
            for block in model.blocks:
                h = block(h, mask, cos, sin)
            states.append(model.norm(h))
    hidden = torch.cat(states)
    empty = torch.zeros(hidden.size(-1))

    def pool(mark):
        if not mark:
            return empty
        row, a, b = mark
        return hidden[row, a:b].mean(0)

    return torch.stack(
        [torch.cat([pool(s) for s in triple]) for triple in marks]
    ).numpy()


def controls(rows):
    positions = []
    spellings = []
    for text, marks, _ in rows:
        positions.append([v for s in marks for v in (s or (0, 0))])
        spellings.append(
            np.concatenate(
                [
                    np.bincount(
                        list(text.encode()[s[0] : s[1]]) if s else [], minlength=256
                    )
                    for s in marks
                ]
            )
        )
    return np.array(positions), np.stack(spellings)


def score(x, labels, n, shuffle=False):
    z = StandardScaler().fit(x[:n]).transform(x)
    y = labels[:n]
    if shuffle:
        y = np.random.default_rng(47).permutation(y)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(z[:n], y)
    if clf.n_iter_[0] >= 1000:
        raise RuntimeError("nonconvergence")
    prediction = clf.predict(z[n:])
    hit = (prediction == labels[n:]).reshape(-1, 3)
    return {
        "items": int(hit.sum()),
        "pairs": int(hit[:, :2].all(1).sum()),
        "families": int(hit.all(1).sum()),
        "per_variant": hit.sum(0).tolist(),
    }


def evaluate(root):
    receipt = json.loads(Path("reports/cognition/COG-EXP-020S2-10m.json").read_bytes())
    result = {
        "panel_sha256": panel_hash(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scores": {},
    }
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for lang in ("en", "es"):
        groups = {}
        result["scores"][lang] = {}
        for task in TASKS:
            fit = panel(lang, task, False)
            test = panel(lang, task, True)
            rows = fit + test
            n = len(fit)
            labels = np.array([r[2] for r in rows])
            groups[task] = rows, labels, n
            position, spelling = controls(rows)
            result["scores"][lang][task] = {
                "fit_families": n // 3,
                "test_families": len(test) // 3,
                "position": score(position, labels, n),
                "spelling": score(spelling, labels, n),
                "starts": [],
            }
        for seed in (11, 23, 47):
            run = Run("reader", lang, seed, "fresh", 610)
            saves = next(
                t["checkpoints"] for t in receipt["trajectories"] if t["key"] == run.key
            )
            for step in (0, 610):
                path = root / f"{run.key}-{step}.pt"
                pin = next(c["sha256"] for c in saves if c["step"] == step)
                if sha(path) != pin:
                    raise ValueError("incorrect snapshot")
                state = torch.load(path, weights_only=True, map_location="cpu")
                if (
                    state["config"] != run.metadata(step)
                    or state["state"]["update_step"] != step
                ):
                    raise ValueError("wrong trajectory")
                model = Backbone("reader").eval()
                model.load_state_dict(state["model"])
                del state
                for task, (rows, labels, n) in groups.items():
                    x = features(model, rows)
                    result["scores"][lang][task]["starts"].append(
                        {
                            "seed": seed,
                            "step": step,
                            "context": score(x, labels, n),
                            "shuffled": score(x, labels, n, True),
                        }
                    )
                print(run.key, step, "scored", flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = evaluate(args.root)
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
