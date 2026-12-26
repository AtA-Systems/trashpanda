"""Constrained global channel selection. No weight updates or generation."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from . import ms8_salient as s
from . import ms8_small as small

TRANSLATE = (
    (
        "The book is on the table.",
        "O livro está sobre a mesa.",
        "本はテーブルの上にあります。",
    ),
    ("I need a towel.", "Preciso de uma toalha.", "タオルが必要です。"),
    ("It is snowing.", "Está nevando.", "雪が降っています。"),
    ("The train arrived early.", "O trem chegou cedo.", "電車は早く着きました。"),
    ("Please open the door.", "Por favor, abra a porta.", "ドアを開けてください。"),
    (
        "I drink coffee every morning.",
        "Bebo café todas as manhãs.",
        "毎朝コーヒーを飲みます。",
    ),
    ("The sky is clear.", "O céu está limpo.", "空は晴れています。"),
    (
        "The children are playing.",
        "As crianças estão brincando.",
        "子供たちは遊んでいます。",
    ),
    (
        "We live near the sea.",
        "Moramos perto do mar.",
        "私たちは海の近くに住んでいます。",
    ),
    (
        "She works at a hospital.",
        "Ela trabalha em um hospital.",
        "彼女は病院で働いています。",
    ),
    ("This bag is heavy.", "Esta bolsa é pesada.", "このかばんは重いです。"),
    ("I forgot my umbrella.", "Esqueci meu guarda-chuva.", "傘を忘れました。"),
)
FACTS = (
    ("What is the capital of Peru?", "Lima."),
    ("Who painted Guernica?", "Pablo Picasso."),
    ("Which element has the symbol Fe?", "Iron."),
    ("What is the currency of India?", "The Indian rupee."),
    ("Who wrote Hamlet?", "William Shakespeare."),
    ("What is the largest ocean?", "The Pacific Ocean."),
    ("Which planet is closest to the Sun?", "Mercury."),
    ("What is the capital of Kenya?", "Nairobi."),
    ("What is the chemical formula of water?", "H2O."),
    ("What is the largest living bird?", "The ostrich."),
    ("Who painted The Starry Night?", "Vincent van Gogh."),
    ("Which country contains Kyoto?", "Japan."),
)
ENGLISH = (
    ("Plural of tooth? One word.", "teeth"),
    ("Opposite of noisy? One word.", "quiet"),
    ("Past tense of swim? One word.", "swam"),
    ("Complete: Neither cat ___ hungry.", "is"),
    ("Correct the sentence: He walk home.", "He walks home."),
    ("Another word for begin: start or finish?", "start"),
    ("Rewrite as a question: You are tired.", "Are you tired?"),
    ("Replace the noun with a pronoun: Maria danced.", "She danced."),
    ("Complete: Two cars ___ parked outside.", "are"),
    ("What color was the ball in: The green ball rolled?", "green"),
    ("Turn into passive voice: Ava closed the gate.", "The gate was closed by Ava."),
    ("Which word is a verb: quickly, jump, blue?", "jump"),
)
REASONING = (
    ("Five rows of four chairs. How many chairs? Number only.", "20"),
    ("Two days before Tuesday? Day only.", "Sunday"),
    ("P precedes Q, Q precedes R. Which is last? Letter only.", "R"),
    ("A coin is heads. Flip it over three times. Heads or tails?", "tails"),
    (
        "Every tree here is tall. Is a short bush necessarily a tree here? Yes or no.",
        "no",
    ),
    (
        "If a lamp is lit only when connected, can it glow disconnected? Yes or no.",
        "no",
    ),
    ("A ticket costs 3. Change from 10 for two tickets? Number only.", "4"),
    ("Add three each time: 2, 5, 8. Next number only.", "11"),
    ("East then turn left. Which direction? One word.", "north"),
    (
        "Sara owns twice as many cups as Tom. Tom has 7. How many does Sara have? Number only.",
        "14",
    ),
    ("Ten people pair up. How many pairs? Number only.", "5"),
    (
        "A red card is inside a sealed box. The box moves upstairs. Where is the card, upstairs or downstairs?",
        "upstairs",
    ),
)
PROTECTED = ("code", "english", "reasoning")
GROUPS = (*PROTECTED, "portuguese", "japanese", "facts")


def pools():
    code = [
        (s.ms8_repair.request(c, "plain"), s.ms8_traincases.answer(c))
        for c in s.ms8_traincases.cases()[4:36]
    ]
    result = {
        "code": code,
        "english": ENGLISH,
        "reasoning": REASONING,
        "portuguese": [(f"Translate to Portuguese: {q}", a) for q, a, _ in TRANSLATE],
        "japanese": [(f"Translate to Japanese: {q}", a) for q, _, a in TRANSLATE],
        "facts": FACTS,
    }
    probes = s.panels()[1]
    questions = [q for v in (*result.values(), *probes.values()) for q, _ in v]
    if len(questions) != 137 or len(set(questions)) != 137:
        raise ValueError("split")
    return result, probes


def plan():
    return {
        "model": small.MODEL,
        "revision": small.REV,
        "seed": 42,
        "budget": 1080,
        "pool": hashlib.sha256(json.dumps(pools()).encode()).hexdigest(),
    }


def views(model, tok, pair):
    # Row of last user/template token predicts first answer; final row predicts EOS.
    n = len(tok(pair[1], add_special_tokens=False)["input_ids"]) + 1
    values = {}
    handles = []

    def capture(i):
        def hook(module, args):
            x = args[0].detach()

            def collect(grad):
                a = (x * grad).abs()[0]
                if len(a) < n or i in values:
                    raise ValueError("capture")
                values[i] = torch.stack((a.mean(0), a[-n:].mean(0)))

            args[0].register_hook(collect)

        return hook

    try:
        for i, l in enumerate(model.model.layers):
            handles.append(l.mlp.down_proj.register_forward_pre_hook(capture(i)))
        s.assistant_loss(model, tok, *pair, backward=True)
        x = torch.stack([values[i] for i in range(len(handles))], dim=1).cpu().double()
        return x / x.sum((1, 2), keepdim=True)
    finally:
        for h in handles:
            h.remove()


def choose(scores, k=1080):
    if set(scores) != set(GROUPS) or not isinstance(k, int) or k < 1:
        raise ValueError("groups")
    a = torch.stack([scores[g] for g in GROUPS]).double()
    if (
        a.ndim != 4
        or a.size(1) != 2
        or not torch.isfinite(a).all()
        or (a < 0).any()
        or (a.sum((2, 3)) - 1).abs().max() > 1e-5
    ):
        raise ValueError("scores")
    _, _, layers, width = a.shape
    flat = a.flatten(2)
    protected = flat[:3]
    cutoff = protected.quantile(0.75, dim=2, keepdim=True)
    allowed = (protected <= cutoff).all(0).all(0)
    # Require positive off-task sensitivity under both views; avoid near-zero denominators.
    utility = (flat[3:].mean(0) / (protected.amax(0) + 1 / (layers * width))).amin(0)
    eligible = allowed & (utility > 0)
    if eligible.sum() < k:
        raise ValueError("insufficient eligible")
    ids = (
        utility.masked_fill(~eligible, -1)
        .argsort(descending=True, stable=True)[:k]
        .tolist()
    )
    selected = [[] for _ in range(layers)]
    for j in sorted(ids):
        selected[j // width].append(j % width)
    rng = random.Random(42)
    control = []
    for rows in selected:
        pool = sorted(set(range(width)) - set(rows))
        if len(pool) < len(rows):
            raise ValueError("control")
        control.append(sorted(rng.sample(pool, len(rows))))
    return {"target": selected, "random": control, "eligible": int(eligible.sum())}


def mask(model, rows):
    if len(rows) != len(model.model.layers):
        raise ValueError("depth")
    # Empty layers are permitted by global selection. Register hooks only where needed.
    from contextlib import ExitStack
    from types import SimpleNamespace

    stack = ExitStack()
    try:
        active = [(l, r) for l, r in zip(model.model.layers, rows, strict=True) if r]
        proxy = SimpleNamespace(model=SimpleNamespace(layers=[l for l, _ in active]))
        stack.enter_context(s.remove_channels(proxy, [r for _, r in active]))
        return stack
    except BaseException:
        stack.close()
        raise


def run():
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in small.gen.GPUS
    ):
        raise RuntimeError("one T4")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    fit, probes = pools()
    model, tok = small.load("fp32")
    model.eval()
    model.requires_grad_(False)
    print(
        json.dumps(
            {
                "plan": plan(),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "load_s": time.monotonic() - start,
            }
        ),
        flush=True,
    )
    scores = {}
    for g, pairs in fit.items():
        scores[g] = torch.stack([views(model, tok, p) for p in pairs]).mean(0).float()
        print(json.dumps({g: s.encode(scores[g])}), flush=True)
    sel = choose(scores)

    def measure():
        return {
            k: [s.assistant_loss(model, tok, *p) for p in pairs]
            for k, pairs in probes.items()
        }

    stock = measure()
    print(json.dumps({"selection": sel, "stock": stock}), flush=True)
    for k in ("target", "random"):
        with mask(model, sel[k]):
            values = measure()
        restored = measure()
        if stock != restored:
            raise ValueError("rollback")
        print(json.dumps({k: values, "restored": restored}), flush=True)
    print(
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "peak": torch.cuda.max_memory_allocated(),
            }
        ),
        flush=True,
    )


def receipt(data):
    lines = data.decode().splitlines()
    if len(lines) != 11:
        raise ValueError("stream")
    h, *groups, b, t, r, f = [
        json.loads(line, object_pairs_hook=small.gen._object) for line in lines
    ]
    if (
        set(h) != {"plan", "gpu", "torch", "cuda", "transformers", "load_s"}
        or h["plan"] != plan()
        or h["gpu"] not in small.gen.GPUS
        or h["transformers"] != "4.57.6"
    ):
        raise ValueError("source")
    if (
        set(f) != {"seconds", "peak"}
        or not 0 < h["load_s"] < f["seconds"]
        or not math.isfinite(f["seconds"])
        or not 0 < f["peak"] < 16 * 2**30
    ):
        raise ValueError("resource")
    sel = choose({k: s.decode(v[k], 2) for k, v in zip(GROUPS, groups, strict=True)})
    if (
        sel != b["selection"]
        or b["stock"] != t["restored"]
        or b["stock"] != r["restored"]
    ):
        raise ValueError("selection or restore")
    values = {"stock": b["stock"], "target": t["target"], "random": r["random"]}
    means = {k: s.summary(v) for k, v in values.items()}
    return {
        "header": h,
        "footer": f,
        "selection": sel,
        "values": values,
        "means": means,
        "private_sha256": hashlib.sha256(data).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(receipt(args.verify.read_bytes()), indent=2, allow_nan=False))
    else:
        run()
