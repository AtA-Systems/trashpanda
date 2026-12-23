"""Recompute 10M feasibility from aggregate S2 receipts without private data or a GPU."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

STARTS = (11, 23, 47)
BYTES = 16384


def require(ok, field):
    if not ok:
        raise ValueError(f"inconsistent S2 receipt: {field}")


def positive(n):
    return math.isfinite(n) and n > 0


def verify(data):
    require(
        data["commit"] == "a469a425d04b785211df287eea81cb9b4790db13"
        and data["device"] == "Tesla T4",
        "source or hardware",
    )
    seconds = data["release_unix"] - data["start_unix"]
    require(0 < seconds <= data["limit_seconds"] == 5400, "allocation")
    runs = data["trajectories"]
    expected = [
        f"{role}-{language}-{seed}-fresh"
        for seed in STARTS
        for language in ("en", "es")
        for role in ("reader", "writer")
    ]
    require([r["key"] for r in runs] == expected, "matrix")
    restart = data["recovery"]
    require(
        restart["key"] == expected[0]
        and restart["step"] == 250
        and restart["before"] == restart["after"]
        and re.fullmatch("[a-f0-9]{64}", restart["before"]),
        "recovery state",
    )
    groups = {}
    sizes = {}
    hashes = set()
    train_seconds = transfer = 0.0
    for i, run in enumerate(runs):
        key = run["key"]
        group = key.rsplit("-", 2)[0]
        reader = key.startswith("reader")
        require(positive(run["seconds"]), key)
        parts = run["segments"]
        bounds = [(0, 250), (250, 610)] if i == 0 else [(0, 610)]
        require([(s["from_step"], s["to_step"]) for s in parts] == bounds, "cursor")
        time = 0.0
        for s in parts:
            require(
                all(
                    positive(s[k])
                    for k in (
                        "mean_train_nats",
                        "bytes_per_second",
                        "first100_bytes_per_second",
                        "peak_allocated",
                    )
                )
                and s["peak_allocated"] <= s["peak_reserved"],
                "training metrics",
            )
            time += (s["to_step"] - s["from_step"]) * BYTES / s["bytes_per_second"]
        train_seconds += time
        saves = run["checkpoints"]
        require([s["step"] for s in saves] == [0, 250, 500, 610], "cadence")
        for s in saves:
            sha = s["sha256"]
            require(
                re.fullmatch("[0-9a-f]{64}", sha) and sha not in hashes,
                "checkpoint identity",
            )
            hashes.add(sha)
            require(
                s["bytes"] > (120_000_000 if s["step"] else 40_000_000)
                and positive(s["transfer_seconds"]),
                "save",
            )
            time += s["transfer_seconds"]
            transfer += s["transfer_seconds"]
        require(time <= run["seconds"], "timing")
        if i == 0:
            require(
                all(restart[k] == saves[1][k] for k in ("sha256", "bytes")),
                "recovered file",
            )
        for phase in ("zero", "final"):
            metrics = run[phase]
            require(
                metrics["primary"]["bytes"] == 1024 * (77 if reader else 512),
                "validation denominator",
            )
            require(
                set(metrics)
                == (
                    {"primary", "whole_word_mask", "complete_word", "partial_word"}
                    if reader
                    else {"primary"}
                ),
                "validation panels",
            )
            for name, item in metrics.items():
                require(
                    0 < item["bytes"] <= metrics["primary"]["bytes"]
                    and positive(item["bits_per_byte"]),
                    "validation metric",
                )
                require(
                    sizes.setdefault((group, name), item["bytes"]) == item["bytes"],
                    "fixed validation",
                )
        groups.setdefault(group, []).append(
            [run[k]["primary"]["bits_per_byte"] for k in ("zero", "final")]
        )
    require(sum(r["seconds"] for r in runs) <= seconds, "cumulative time")
    losses = {
        group: [mean(x) for x in zip(*rows, strict=True)]
        for group, rows in groups.items()
    }
    train_bytes = 610 * BYTES * len(runs)
    # 12 baseline/final pairs, plus an additional whole-word pass for six readers.
    validation_bytes = 36 * 524288
    flops = (train_bytes + validation_bytes // 3) * 78_481_152
    require(flops <= 1.5e16, "estimated FLOPs")
    return {
        "mean_bits_per_byte_zero_final": losses,
        "improved_all_groups": all(a > b for a, b in losses.values()),
        "source_bytes": train_bytes,
        "estimated_dense_flops_including_validation": flops,
        "allocation_seconds": seconds,
        "training_seconds": train_seconds,
        "checkpoint_transfer_seconds": transfer,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    print(
        json.dumps(
            verify(json.loads(parser.parse_args().receipt.read_bytes())), indent=2
        )
    )
