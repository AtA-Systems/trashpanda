"""Replay COG-J-077 on the single selected intermediate S2C reader, on CPU."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch

from scripts import converge_ms6_s2 as c
from scripts import probe_ms6_s2 as probe

PIN = "e50d34e0be245d24e5d520ca713a147bf7a8827572b7834e6432326165e426a7"
BASELINE = Path("reports/cognition/COG-EXP-020S2-probe.json")


def evaluate(path):
    start = time.monotonic()
    baseline = json.loads(BASELINE.read_bytes())
    if probe.panel_hash() != baseline["panel_sha256"]:
        raise ValueError("panel changed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run = probe.Run("reader", "en", 23, "fresh", 610)
    row = next(
        t
        for t in json.loads(c.RECEIPT.read_bytes())["trajectories"]
        if t["key"] == run.key
    )
    model = probe.Backbone("reader").eval()
    opt = torch.optim.AdamW(
        [{"params": [v for v in model.parameters() if v.ndim == a]} for a in (1, 2)]
    )
    history = c.restore_continuation(
        path,
        PIN,
        c.config(run, row["checkpoints"][-1]["sha256"]),
        row["final"]["primary"]["bits_per_byte"],
        model,
        opt,
        torch.amp.GradScaler("cpu"),
    )
    if (
        c.decision(history)["best_step"] != 8485
        or c.BASE + c.EVERY * (len(history) - 1) != 8485
    ):
        raise ValueError("wrong best step")
    del opt
    scores = {}
    for task in probe.TASKS:
        fit = probe.panel("en", task, False)
        rows = fit + probe.panel("en", task, True)
        labels = np.array([r[2] for r in rows])
        x = probe.features(model, rows)
        scores[task] = {
            "context": probe.score(x, labels, len(fit)),
            "shuffled": probe.score(x, labels, len(fit), True),
        }
    return {
        "key": run.key,
        "step": 8485,
        "sha256": PIN,
        "validation": history[-1],
        "panel_sha256": baseline["panel_sha256"],
        "scores": scores,
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.checkpoint)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
