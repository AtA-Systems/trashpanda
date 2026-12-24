"""Frozen S2C writer samples and counterbalanced next-string preferences."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts import converge_ms6_s2 as c

PINS = {
    "en": (7985, "13290af3c2d5376f3e646cdd87e81f1fc6db8faf4888c2684b3f8dcfa2e62f8e"),
    "es": (7735, "00f8ebc908c3f9f316e9aa353633c74ef9c4f813acc8ad93a72830a6c26c98b8"),
}
PROMPTS = {
    "en": [
        "On a quiet morning, the old man opened the door and",
        "The main reason people move to cities is",
        "Maya put the apple in the refrigerator. Later, she took the apple out of the",
    ],
    "es": [
        "Una mañana tranquila, el anciano abrió la puerta y",
        "La principal razón por la que la gente se muda a las ciudades es",
        "Maya puso la manzana en la nevera. Más tarde, sacó la manzana de la",
    ],
}
# Keep both values present. Swap their assignment and query each name in turn.
CASES = {
    "en": [
        ("Ana lives in {}. Luis lives in {}. {} lives in", "Paris", "London"),
        (
            "Ana ordered the {}. Luis ordered the {}. The order for {} was the",
            "soup",
            "salad",
        ),
        (
            "Ana has a {} bike. Luis has a {} bike. The color of the bike belonging to {} is",
            "red",
            "blue",
        ),
        (
            "Ana put the keys in the {}. Luis put the keys in the {}. {} left the keys in the",
            "drawer",
            "box",
        ),
        (
            "Ana arrived on {}. Luis arrived on {}. The day {} arrived was",
            "Monday",
            "Friday",
        ),
        (
            "Ana plays the {}. Luis plays the {}. The instrument played by {} is the",
            "piano",
            "violin",
        ),
        ("Ana adopted a {}. Luis adopted a {}. {} adopted a", "cat", "dog"),
        ("Ana went by {}. Luis went by {}. {} traveled by", "train", "bus"),
    ],
    "es": [
        ("Ana vive en {}. Luis vive en {}. {} vive en", "París", "Londres"),
        (
            "Ana pidió la {}. Luis pidió la {}. El pedido de {} fue la",
            "sopa",
            "ensalada",
        ),
        (
            "Ana tiene una bicicleta de color {}. Luis tiene una bicicleta de color {}. El color de la bicicleta de {} es",
            "rojo",
            "azul",
        ),
        (
            "Ana puso las llaves en la {}. Luis puso las llaves en la {}. {} dejó las llaves en la",
            "bolsa",
            "caja",
        ),
        (
            "Ana llegó el {}. Luis llegó el {}. El día en que llegó {} fue el",
            "lunes",
            "viernes",
        ),
        (
            "Ana toca el {}. Luis toca el {}. El instrumento que toca {} es el",
            "piano",
            "violín",
        ),
        ("Ana adoptó un {}. Luis adoptó un {}. {} adoptó un", "gato", "perro"),
        ("Ana fue en {}. Luis fue en {}. {} viajó en", "tren", "autobús"),
    ],
}


def logits(model, data):
    # Training blocks require 512 positions. Causality hides right padding.
    if len(data) >= 512:
        raise ValueError("prefix too long")
    x = torch.tensor([[256, *data, *([0] * (511 - len(data)))]])
    return model(x, torch.arange(512)[None])[0, : len(data) + 1]


def sample(model, prompt, seed):
    rng = torch.Generator().manual_seed(seed)
    data = bytearray(prompt.encode())
    for _ in range(160):
        probs = (logits(model, data)[-1, :256] / 0.8).softmax(0)
        data.append(torch.multinomial(probs, 1, generator=rng).item())
    return bytes(data[len(prompt.encode()) :]).decode(errors="replace")


def logprob(model, prompt, value):
    prefix = prompt.encode()
    suffix = (" " + value + ".").encode()
    scores = logits(model, prefix + suffix[:-1])[len(prefix) :].log_softmax(-1)
    return scores.gather(1, torch.tensor(list(suffix))[:, None]).double().sum().item()


def contrasts(model, case):
    template, a, b = case
    margins = []
    for first, second in ((a, b), (b, a)):
        for name, correct, foil in [("Ana", first, second), ("Luis", second, first)]:
            prompt = template.format(first, second, name)
            margins.append(
                logprob(model, prompt, correct) - logprob(model, prompt, foil)
            )
    return margins


def load(path, lang):
    step, pin = PINS[lang]
    run = c.cp.Run("writer", lang, 47, "fresh", 610)
    row = next(
        t
        for t in json.loads(c.RECEIPT.read_bytes())["trajectories"]
        if t["key"] == run.key
    )
    model = c.Backbone("writer").eval()
    opt = torch.optim.AdamW(
        [{"params": [v for v in model.parameters() if v.ndim == a]} for a in (1, 2)]
    )
    history = c.restore_continuation(
        path,
        pin,
        c.config(run, row["checkpoints"][-1]["sha256"]),
        row["final"]["primary"]["bits_per_byte"],
        model,
        opt,
        torch.amp.GradScaler("cpu"),
    )
    if (
        c.decision(history)["best_step"] != step
        or c.BASE + c.EVERY * (len(history) - 1) != step
    ):
        raise ValueError("wrong best step")
    return model, history[-1]


def evaluate(root):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    result = {}
    for lang, (step, pin) in PINS.items():
        model, loss = load(root / (lang + ".pt"), lang)
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            samples = [sample(model, p, i + 47) for i, p in enumerate(PROMPTS[lang])]
            margins = [contrasts(model, case) for case in CASES[lang]]
        result[lang] = {
            "step": step,
            "sha256": pin,
            "validation": loss,
            "samples": samples,
            "margins": margins,
        }
    return {
        "writers": result,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cpu": platform.machine(),
        "seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = evaluate(args.root)
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
