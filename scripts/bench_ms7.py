"""MS7 synthetic training concurrency calibration. No model or dataset downloads."""

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch import nn

PARAMS = 4_991_873
WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
MICROS = (4, 8, 16, 32)
PROFILES = {"mixed128": (128, False), "mixed256": (256, False), "five256": (256, True)}
WINDOW = 5
RESERVE = 2 * 1024**3


def layers(d, heads, ff):
    return nn.Sequential(
        *(
            nn.TransformerEncoderLayer(
                d,
                heads,
                ff,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                layer_norm_eps=1e-12,
            )
            for _ in range(2)
        )
    )


class Scratch(nn.Module):
    """Shape proxy, not a pretrained checkpoint implementation."""

    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(30522, 128)
        self.positions = nn.Embedding(512, 128)
        self.segment = nn.Embedding(2, 128)
        self.norm = nn.LayerNorm(128, eps=1e-12)
        self.match = layers(128, 2, 512)
        self.project = nn.Linear(144, 192)
        self.action = nn.Parameter(torch.randn(2, 192) * 0.02)
        self.choose = layers(192, 4, 384)
        self.score = nn.Linear(192, 1)

    def forward(self, ids, features):
        n, k, length = ids.shape
        pos = torch.arange(length, device=ids.device)
        hidden = (
            self.words(ids.flatten(0, 1))
            + self.positions(pos)
            + self.segment((pos >= 16).long())
        )
        cls = self.match(self.norm(hidden))[:, 0, :].reshape(n, k, 128)
        x = self.project(torch.cat([cls, features], -1))
        action = self.action[int(k > 1)].to(x.dtype).expand(n, 1, -1)
        return self.score(self.choose(torch.cat([x, action], 1))).squeeze(-1)


def batches(profile, micro, seed, device):
    length, stress = PROFILES[profile]
    gen = torch.Generator().manual_seed(seed)

    def make(k):
        ids = torch.randint(1, 30522, (micro, k, length), generator=gen)
        ids[:, :, 0] = 101
        ids[:, :, 1:16] = ids[:, :1, 1:16].clone()
        features = torch.randn(micro, k, 16, generator=gen)
        labels = torch.randint(0, k + 1, (micro,), generator=gen)
        return tuple(t.to(device) for t in (ids, features, labels))

    return [make(5 if stress or i % 2 else 1) for i in range(64 // micro)]


class Lane:
    def __init__(self, i, profile, micro):
        self.stream = torch.cuda.Stream()
        torch.manual_seed(7300 + i)
        with torch.cuda.stream(self.stream):
            self.model = Scratch().cuda().train()
            if sum(p.numel() for p in self.model.parameters()) != PARAMS:
                raise RuntimeError("wrong model size")
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.0001, fused=True)
            self.scaler = torch.amp.GradScaler(
                "cuda", init_scale=128.0, growth_interval=1000000
            )
            self.data = batches(profile, micro, 8300 + i, "cuda")
            self.loss = torch.zeros((), device="cuda")
            self.before = self.model.project.weight.detach().clone()
            self.begin = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)

    def backward(self, i):
        with torch.cuda.stream(self.stream):
            if i == 0:
                self.opt.zero_grad(set_to_none=True)
                self.begin.record()
            ids, x, y = self.data[i]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(self.model(ids, x), y) / len(
                    self.data
                )
            self.loss += loss.detach()
            self.scaler.scale(loss).backward()

    def step(self):
        with torch.cuda.stream(self.stream):
            self.scaler.step(self.opt)
            self.scaler.update()
            self.end.record()


def update(lanes):
    for i in range(len(lanes[0].data)):
        for lane in lanes:
            lane.backward(i)
    for lane in lanes:
        lane.step()
    torch.cuda.synchronize()


def emit(tag, **fields):
    print(
        json.dumps(dict(tag=tag, **fields), allow_nan=False, separators=(",", ":")),
        flush=True,
    )


def measure(profile, micro, n, deadline):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free, _ = torch.cuda.mem_get_info()
    lanes = [Lane(i, profile, micro) for i in range(n)]
    torch.cuda.synchronize()
    for _ in range(3):
        update(lanes)
    times = []
    steps = []
    overlaps = []
    util = []
    for _ in range(3):
        count = 0
        start = time.monotonic()
        while time.monotonic() - start < WINDOW:
            if time.monotonic() >= deadline:
                raise TimeoutError
            update(lanes)
            count += 1
        times.append(time.monotonic() - start)
        steps.append(count)
        # Intersect last-update event spans. This does not prove simultaneous kernels.
        origin = lanes[0].begin
        spans = [
            (origin.elapsed_time(t.begin), origin.elapsed_time(t.end)) for t in lanes
        ]
        common = max(0, min(b for a, b in spans) - max(a for a, b in spans))
        overlaps.append(common / (max(b for a, b in spans) - min(a for a, b in spans)))
        try:
            util.append(
                int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=utilization.gpu",
                            "--format=csv,noheader,nounits",
                            "-i",
                            "0",
                        ],
                        timeout=3,
                        text=True,
                    ).strip()
                )
            )
        except (ValueError, OSError, subprocess.SubprocessError):
            util.append(None)
    for lane in lanes:
        if (
            not math.isfinite(lane.loss.item())
            or lane.scaler.get_scale() != 128.0
            or torch.equal(lane.before, lane.model.project.weight)
            or not torch.isfinite(lane.model.project.weight).all().item()
            or lane.opt.state[lane.model.project.weight]["step"].item()
            != 3 + sum(steps)
        ):
            raise RuntimeError("invalid or skipped updates")
    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    remaining = min(torch.cuda.mem_get_info()[0], free - reserved)
    row = {
        "profile": profile,
        "micro": micro,
        "lanes": n,
        "seconds": times,
        "updates": steps,
        "overlap": overlaps,
        "util": util,
        "allocated": allocated,
        "reserved": reserved,
        "remaining": remaining,
        "free_start": free,
        "checks": n,
        "loss_sum": sum(t.loss.item() for t in lanes),
    }
    emit("case", **row)
    return row


def rate(row):
    return (
        statistics.median(
            x / y for x, y in zip(row["updates"], row["seconds"], strict=True)
        )
        * row["lanes"]
    )


def safe(row, n):
    return (
        row["free_start"] - math.ceil(row["reserved"] * n / row["lanes"]) >= RESERVE
        and row["remaining"] >= RESERVE
    )


def schedule(profile, run):
    # Tune solo, then keep the best safe single-run batch fixed while adding lanes.
    rows = []
    for micro in MICROS:
        if rows and not safe(rows[-1], 2):
            break
        rows.append(run(profile, micro, 1))
    best = max((r for r in rows if safe(r, 1)), key=rate)
    sweeps = [best]
    if profile == "mixed256" and best["micro"] != 4:
        sweeps.append(rows[0])
    for initial in sweeps:
        last = initial
        for n in WIDTHS[1:]:
            if not safe(last, n):
                break
            last = run(profile, initial["micro"], n)
            rows.append(last)
    return rows


def run(seconds):
    deadline = time.monotonic() + seconds
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("one T4 required")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    emit(
        "hardware",
        name=torch.cuda.get_device_name(),
        memory=torch.cuda.get_device_properties(0).total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        params=PARAMS,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
    )

    def trial(p, m, n):
        if deadline - time.monotonic() < 90:
            raise TimeoutError
        return measure(p, m, n, deadline)

    for profile in PROFILES:
        schedule(profile, trial)
    emit("complete")


def verify(records):
    it = iter(records)
    hw = next(it)
    if (
        hw["tag"] != "hardware"
        or "T4" not in hw["name"]
        or hw["params"] != PARAMS
        or hw["script"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("hardware or runner mismatch")

    def check(p, m, n):
        r = next(it)
        if (
            (r["tag"], r["profile"], r["micro"], r["lanes"], r["checks"])
            != ("case", p, m, n, n)
            or any(len(r[k]) != 3 for k in ("seconds", "updates", "overlap", "util"))
            or not all(math.isfinite(s) and s >= WINDOW for s in r["seconds"])
            or not all(type(x) is int and x > 0 for x in r["updates"])
            or not all(0 <= x <= 1 for x in r["overlap"])
            or not math.isfinite(r["loss_sum"])
            or not 0 < r["allocated"] <= r["reserved"] <= hw["memory"]
            or r["remaining"] > r["free_start"] - r["reserved"]
        ):
            raise ValueError("invalid case")
        return r

    for profile in PROFILES:
        rows = schedule(profile, check)
        valid = [r for r in rows if safe(r, r["lanes"])]
        best = max(valid, key=rate)
        lean = min(
            (r for r in valid if rate(r) >= 0.95 * rate(best)), key=lambda r: r["lanes"]
        )
        print(
            profile,
            "peak",
            best["lanes"],
            round(rate(best), 3),
            "within 5%",
            lean["lanes"],
            "safe tested",
            max(r["lanes"] for r in valid),
        )
    if next(it) != {"tag": "complete"} or next(it, None) is not None:
        raise ValueError("incomplete or extra records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", type=Path)
    group.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text())["records"])
    elif 90 < args.seconds <= 3300:
        run(args.seconds)
    else:
        parser.error("expected 91..3300 seconds")
