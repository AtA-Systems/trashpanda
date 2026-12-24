"""S2E: unmarked passage-only cache, two later queries, no decoder access to text."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LANGS = ("en", "es")
TASKS = ("roles", "negation", "reference", "quantity", "date")
SEEDS = (11, 23, 47)
ARMS = ("full", "mean", "question")
VARIANTS = ("original", "swap", "paraphrase", "missing0", "missing1")
FIT = 40
TEST = 16
PINS = (
    Path(__file__).resolve().parents[1] / "reports/cognition/COG-EXP-020S2D-inputs.json"
)
FEMALE = [
    "Ada",
    "Ana",
    "Eva",
    "Lia",
    "Lea",
    "Zoe",
    "Mia",
    "Ina",
    "Sara",
    "Rosa",
    "Lola",
    "Mara",
    "Vera",
    "Nina",
    "Alba",
    "Gina",
]
MALE = [
    "Leo",
    "Max",
    "Tom",
    "Sam",
    "Ben",
    "Ian",
    "Roy",
    "Noe",
    "Hugo",
    "Luis",
    "Raul",
    "Ivan",
    "Omar",
    "Alan",
    "Pablo",
    "Mario",
]


def entities(i):
    # Fixed disjoint Latin-script names; 8 x 5 fit and 4 x 4 held-out pairs for reference.
    if i < FIT:
        return FEMALE[i % 8], MALE[(i % 8 + i // 8) % 8]
    j = i - FIT
    return FEMALE[8 + j % 4], MALE[8 + (j % 4 + j // 4) % 4]


def nonce(i):
    return (
        "Zel",
        "Nor",
        "Vil",
        "Kav",
        "Brel",
        "Sur",
        "Fren",
        "Lum",
        "Tir",
        "Jom",
        "Cal",
        "Per",
        "Del",
        "Yor",
    )[i // 8] + ("avi", "uno", "ira", "ena", "ori", "umi", "ilo", "exa")[i % 8]


def passage(lang, task, i, variant):
    es = lang == "es"
    a, b = entities(i)
    if task != "reference":
        a, b = nonce(2 * i), nonce(2 * i + 1)
    # Mention order varies independently of assignment and query order.
    first, second = (a, b) if i % 2 == 0 else (b, a)
    pre = f"{first} y {second} llegaron. " if es else f"{first} and {second} arrived. "
    flip = (i // 2 % 2 == 1) != (variant == "swap")
    para = variant == "paraphrase"
    m0, m1 = variant == "missing0", variant == "missing1"
    x, y = (b, a) if flip else (a, b)
    options = (a, b)
    gold = (x, y)
    if task == "roles":
        if es:
            body = f"{x} envió el paquete a {y}."
            if para:
                body = f"El paquete fue enviado a {y} por {x}."
            if m0:
                body = f"El paquete fue enviado a {y}."
            if m1:
                body = f"{x} envió el paquete."
        else:
            body = f"{x} sent the parcel to {y}."
            if para:
                body = f"The parcel was sent to {y} by {x}."
            if m0:
                body = f"The parcel was sent to {y}."
            if m1:
                body = f"{x} sent the parcel."
    elif task == "negation":
        if es:
            lines = [
                f"{x} no pagó." if m0 else f"{x} firmó pero no pagó.",
                f"{y} no firmó." if m1 else f"{y} pagó pero no firmó.",
            ]
            if para:
                lines = [f"{x} no pagó, pero sí firmó.", f"{y} no firmó, pero sí pagó."]
        else:
            lines = [
                f"{x} did not pay." if m0 else f"{x} signed but did not pay.",
                f"{y} did not sign." if m1 else f"{y} paid but did not sign.",
            ]
            if para:
                lines = [
                    f"{x} did not pay but did sign.",
                    f"{y} did not sign but did pay.",
                ]
        body = " ".join(lines[:: (-1 if i % 2 else 1)])
    elif task == "reference":
        she, he = ("Ella", "Él") if es else ("She", "He")
        u, v = (he, she) if flip else (she, he)
        if es:
            lines = [
                "Se oyó música." if m0 else f"{u} sonrió.",
                "Sonó el teléfono." if m1 else f"{v} asintió.",
            ]
            if para:
                lines = [f"{u} también sonrió.", f"{v} también asintió."]
        else:
            lines = [
                "Music played." if m0 else f"{u} smiled.",
                "The phone rang." if m1 else f"{v} nodded.",
            ]
            if para:
                lines = [f"{u} also smiled.", f"{v} also nodded."]
        body = " ".join(lines[:: (-1 if (i % 2 == 1) != para else 1)])
    else:
        if task == "quantity":
            options = tuple(str(101 + (k * 137) % 887) for k in (2 * i, 2 * i + 1))
            form = "{} recibió {} tornillos." if es else "{} received {} bolts."
            if para:
                form = (
                    "A {} le entregaron {} tornillos."
                    if es
                    else "{} was given {} bolts."
                )
        else:
            options = tuple(
                f"{2030 + k // 12:04d}-{1 + k % 12:02d}-{1 + (k * 7) % 27:02d}"
                for k in (2 * i, 2 * i + 1)
            )
            form = "{} firmó el {}." if es else "{} signed on {}."
            if para:
                form = (
                    "La fecha de la firma de {} fue el {}."
                    if es
                    else "The signing date for {} was {}."
                )
        gold = options[::-1] if flip else options
        lines = [
            form.format("Alex" if m0 else a, gold[0]),
            form.format("Alex" if m1 else b, gold[1]),
        ]
        body = " ".join(lines[:: (-1 if (i % 2 == 1) != para else 1)])
    return pre + body, options, (None if m0 else gold[0], None if m1 else gold[1])


def questions(lang, task, i):
    es = lang == "es"
    test = i >= FIT
    if task == "roles":
        if es:
            return (
                (
                    "¿Quién fue el remitente del paquete?",
                    "¿A quién iba dirigido el paquete?",
                )
                if test
                else ("¿Quién envió el paquete?", "¿A quién se envió el paquete?")
            )
        return (
            ("Who was the sender of the parcel?", "Who was the parcel addressed to?")
            if test
            else ("Who sent the parcel?", "Who was the parcel sent to?")
        )
    if task == "negation":
        if es:
            return (
                ("¿Quién puso su firma?", "¿Quién hizo el pago?")
                if test
                else ("¿Quién firmó?", "¿Quién pagó?")
            )
        return (
            ("Who gave their signature?", "Who made the payment?")
            if test
            else ("Who signed?", "Who paid?")
        )
    if task == "reference":
        if es:
            return (
                ("¿Qué persona sonrió?", "¿Qué persona asintió?")
                if test
                else ("¿Quién sonrió?", "¿Quién asintió?")
            )
        return (
            ("Which person smiled?", "Which person nodded?")
            if test
            else ("Who smiled?", "Who nodded?")
        )
    if task == "quantity":
        if es:
            form = (
                "¿Qué cantidad de tornillos recibió {}?"
                if test
                else "¿Cuántos tornillos recibió {}?"
            )
        else:
            form = (
                "What was the number of bolts given to {}?"
                if test
                else "How many bolts did {} receive?"
            )
    elif es:
        form = "¿En qué fecha firmó {}?" if test else "¿Cuándo firmó {}?"
    else:
        form = "On what date did {} sign?" if test else "When did {} sign?"
    return tuple(form.format(nonce(k)) for k in (2 * i, 2 * i + 1))


def panel(lang):
    # Order: split, task, family, variant, query. Never pass metadata to a receiver.
    for lo, hi in ((0, FIT), (FIT, FIT + TEST)):
        for task in TASKS:
            for i in range(lo, hi):
                for variant in VARIANTS:
                    text, opts, gold = passage(lang, task, i, variant)
                    for question, answer in zip(
                        questions(lang, task, i), gold, strict=True
                    ):
                        yield (
                            text,
                            question,
                            opts,
                            2 if answer is None else opts.index(answer),
                        )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel_hash(lang):
    return hashlib.sha256(
        json.dumps(list(panel(lang)), ensure_ascii=False).encode()
    ).hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def load(root):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    for filename, sha in json.loads(PINS.read_bytes())["mde"]["files"].items():
        if digest(root / filename) != sha:
            raise ValueError("wrong model inputs")
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForQuestionAnswering.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if info["missing_keys"] or info.get("mismatched_keys") or not tok.is_fast:
        raise ValueError("weight or tokenizer mismatch")
    return model.eval().requires_grad_(False), tok


@torch.inference_mode()
def encode(model, tok, texts):
    states = []
    for n in range(0, len(texts), 24):
        inp = tok(
            texts[n : n + 24],
            padding=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        mask = inp.pop("special_tokens_mask").eq(0) & inp.attention_mask.bool()
        h = model.base_model(**inp).last_hidden_state
        for row, m in zip(h, mask, strict=True):
            x = row[m].half().contiguous()
            if not len(x) or not torch.isfinite(x).all():
                raise ValueError("invalid message")
            states.append(x)
    return states


@torch.inference_mode()
def cache(root, out, lang):
    import transformers

    from scripts.probe_ms6_pretrained import decode

    start = time.monotonic()
    model, tok = load(root)
    texts = list(
        dict.fromkeys(
            passage(lang, t, i, v)[0]
            for t in TASKS
            for i in range(FIT + TEST)
            for v in VARIANTS
        )
    )
    passages = encode(model, tok, texts)
    print(
        lang, "passage cache sealed", len(texts), time.monotonic() - start, flush=True
    )
    rows = list(panel(lang))
    queries = list(dict.fromkeys(s for _, q, opts, _ in rows for s in (q, *opts)))
    vectors = encode(model, tok, queries)
    pid = {s: i for i, s in enumerate(texts)}
    qid = {s: i for i, s in enumerate(queries)}
    indices = torch.tensor(
        [[pid[p], qid[q], qid[a], qid[b], label] for p, q, (a, b), label in rows]
    )
    blob = out / f"{lang}.pt"
    with blob.open("xb") as f:
        torch.save({"passages": passages, "queries": vectors, "indices": indices}, f)
    print(lang, "queries cached", len(queries), time.monotonic() - start, flush=True)
    # Native QA is a separate joint-input baseline, never a receiver feature.
    native = []
    test = rows[FIT * len(TASKS) * 10 :]
    for n in range(0, len(test), 24):
        block = test[n : n + 24]
        inputs = tok(
            [r[1] for r in block],
            [r[0] for r in block],
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = inputs.pop("offset_mapping").tolist()
        outputs = model(**inputs)
        for j, (text, _, _, _) in enumerate(block):
            native.append(
                decode(
                    outputs.start_logits[j].tolist(),
                    outputs.end_logits[j].tolist(),
                    offsets[j],
                    inputs.sequence_ids(j),
                    text,
                )
            )
    save(
        out / f"{lang}.json",
        {
            "panel": panel_hash(lang),
            "cache": digest(blob),
            "passages": len(texts),
            "queries": len(queries),
            "tokens": sum(map(len, passages)),
            "native": native,
            "seconds": time.monotonic() - start,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "cpu": platform.machine(),
        },
    )


class Receiver(nn.Module):
    """Score each option with the same function. Abstention has fixed logit zero."""

    def __init__(self, width=768):
        super().__init__()
        self.query = nn.Linear(2 * width, 64)
        self.kv = nn.Linear(width, 128)
        self.read = nn.Sequential(
            nn.Linear(64 * 3 + 2, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, h, valid, q, opts):
        # All attention is inside the receiver, downstream of the sealed message.
        question = q[:, None, :].expand_as(opts)
        query = self.query(torch.cat([question, opts], -1))
        k, v = self.kv(h).chunk(2, -1)
        weights = (
            torch.einsum(
                "bchd,bthd->bcht",
                query.unflatten(-1, (4, 16)),
                k.unflatten(-1, (4, 16)),
            )
            / 4
        )
        os = (opts @ h.transpose(1, 2)) / h.size(-1)
        qs = (question @ h.transpose(1, 2)) / h.size(-1)
        weights = weights + 8 * torch.stack([os, qs, os + qs, 0 * os], 2)
        attn = weights.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        context = torch.einsum(
            "bcht,bthd->bchd", attn, v.unflatten(-1, (4, 16))
        ).flatten(2)
        match = torch.stack(
            [(attn[:, :, 0] * os).sum(-1), (attn[:, :, 1] * qs).sum(-1)], -1
        )
        logits = self.read(
            torch.cat([query, context, query * context, match], -1)
        ).squeeze(-1)
        return F.pad(logits, (0, 1))


def norm(x, center):
    return F.normalize(x - center, dim=-1) * x.size(-1) ** 0.5


def tensors(root, lang):
    path = root / f"{lang}.pt"
    meta = json.loads((root / f"{lang}.json").read_bytes())
    if digest(path) != meta["cache"] or panel_hash(lang) != meta["panel"]:
        raise ValueError("cache mismatch")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    lengths = torch.tensor(list(map(len, raw["passages"])))
    h = nn.utils.rnn.pad_sequence(raw["passages"], batch_first=True).float()
    mask = torch.arange(h.size(1))[None, :] < lengths[:, None]
    q = torch.stack([v.float().mean(0) for v in raw["queries"]])
    return h, mask, q, raw["indices"]


def prepare(data, arm, center):
    h, mask, q, ids = data
    if arm == "mean":
        h = h.sum(1, keepdim=True) / mask.sum(1)[:, None, None]
        mask = mask[:, :1]
    if arm == "question":
        h = torch.zeros_like(h[:, :1])
        mask = mask[:, :1]
    else:
        h = norm(h, center).masked_fill(~mask[:, :, None], 0)
    return h, mask, norm(q, center), ids


def infer(net, data, rows):
    h, mask, q, _ = data
    p = rows[:, 0]
    return net(h[p], mask[p], q[rows[:, 1]], q[rows[:, 2:4]])


def scrambled(rows, seed):
    # Permute the five passage messages together for both questions within a family.
    rng = torch.Generator().manual_seed(seed)
    view = rows.view(-1, 5, 2, 5)
    out = view.clone()
    for old, new in zip(view, out, strict=True):
        new[:, :, 0] = old[torch.randperm(5, generator=rng), :, 0]
    return out.view_as(rows)


@torch.no_grad()
def predict(net, data, rows):
    logits = torch.cat([infer(net, data, b) for b in rows.split(64)])
    if not torch.isfinite(logits).all():
        raise ValueError("invalid scores")
    return "".join(map(str, logits.argmax(1).tolist()))


def train(root, out, lang, arm, seed):
    start = time.monotonic()
    torch.manual_seed(seed)
    data = tensors(root, lang)
    n = FIT * len(TASKS) * 10
    rows = data[-1][:n]
    h, mask = data[:2]
    p = rows[:, 0].unique()
    center = (
        h[p].sum((0, 1)) / mask[p].sum()
        if arm != "question"
        else torch.zeros(h.size(-1))
    )
    train_data = prepare(data, arm, center)
    del data, h, mask
    net = Receiver()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    for _ in range(16):
        total = 0.0
        for ix in torch.randperm(n).split(64):
            batch = rows[ix]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(infer(net, train_data, batch), batch[:, -1])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / n)
    net.eval()
    scores = {}
    for target in LANGS if lang == "en" else ("es",):
        test = (
            train_data
            if target == lang
            else prepare(tensors(root, target), arm, center)
        )
        testrows = test[-1][n:]
        scores[target] = {"pred": predict(net, test, testrows)}
        if arm != "question":
            scores[target]["shuffle"] = [
                predict(net, test, scrambled(testrows, s)) for s in range(101, 111)
            ]
    save(
        out / f"{lang}-{arm}-{seed}.json",
        {
            "fit": lang,
            "arm": arm,
            "seed": seed,
            "losses": losses,
            "scores": scores,
            "parameters": sum(p.numel() for p in net.parameters()),
            "seconds": time.monotonic() - start,
        },
    )


def labels(lang):
    return "".join(str(y) for *_, y in list(panel(lang))[FIT * len(TASKS) * 10 :])


def native_labels(lang, native):
    rows = list(panel(lang))[FIT * len(TASKS) * 10 :]
    return "".join(
        "2" if margin <= 0 else str(opts.index(span)) if span in opts else "3"
        for (_, _, opts, _), (span, margin) in zip(rows, native, strict=True)
    )


def metrics(pred, gold):
    if len(pred) != len(gold) or len(gold) != TEST * 10 * len(TASKS):
        raise ValueError("wrong panel")
    hit = torch.tensor([a == b for a, b in zip(pred, gold, strict=True)]).view(
        len(TASKS), TEST, 5, 2
    )
    return {
        k: x.sum(1).tolist()
        for k, x in {
            "contrast": hit[:, :, :3].all(2).all(2),
            "complete": hit.all(2).all(2),
            "items": hit.sum((2, 3)),
            "abstain": hit[:, :, 3, 0].int() + hit[:, :, 4, 1],
            "retained": hit[:, :, 3, 1].int() + hit[:, :, 4, 0],
            "pair": hit[:, :, :2].all(2).all(2),
        }.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["cache", "fit"])
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "cache":
        if args.model is None:
            p.error("model required")
        for lang in LANGS:
            if not (args.out / f"{lang}.json").exists():
                cache(args.model, args.out, lang)
    else:
        for lang in LANGS:
            for arm in ARMS:
                for seed in SEEDS:
                    if not (args.out / f"{lang}-{arm}-{seed}.json").exists():
                        train(args.out, args.out, lang, arm, seed)
                        print("finished", lang, arm, seed, flush=True)


if __name__ == "__main__":
    main()
