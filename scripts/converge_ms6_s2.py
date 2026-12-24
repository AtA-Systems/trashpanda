"""S2C: concurrent adaptive continuation, only the original automatic 10M.

PYTHONPATH=src python -m scripts.converge_ms6_s2 SMALL STARTS OUT --seconds N
STARTS contains KEY.pt for each original reader/writer key in the 10M receipt.
For recovery use KEY.pt from the original receipt plus KEY.resume.pt and its
trusted KEY.resume.sha256. Never renew the external deadline. stdout is a
serialized S2 checkpoint pipe (additional header: record). A controller must
persist and verify each file before replying with its SHA-256 plus newline.
"""

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.train_ms6_s2 import (
    Backbone,
    Stream,
    microbatches,
    seed,
    train_update,
    warmup,
)
from trashpanda.cognition import s2_checkpoint as cp

EVERY = 125
BASE = 610
RATES = (3e-4, 1.5e-4, 7.5e-5, 3.75e-5)
RECEIPT = Path("reports/cognition/COG-EXP-020S2-10m.json")


def decision(values):
    """Replay patience deterministically, including the original step-610 reading."""
    if not values or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("invalid validation trace")
    ref = values[0]
    best = level = stale = 0
    stop = False
    reduced = False
    reset = False
    for i, x in enumerate(values[1:], 1):
        if stop:
            raise ValueError("work after convergence")
        if x < values[best]:
            best = i
        if i < 2:
            continue
        smooth = mean(values[i - 2 : i + 1])
        reset = ref - smooth >= 0.002
        if reset:
            stale = 0
            ref = smooth
        else:
            stale += 1
        reduced = stale >= 5 and level < len(RATES) - 1
        if reduced:
            level += 1
            stale = 0
        if level == 3 and stale >= 10 and i - best >= 10:
            last = values[i - 5 : i + 1]
            center = mean(last)
            stop = (
                max(last) - min(last) <= 0.005 * center
                and abs(mean(last[:3]) - mean(last[3:])) <= 0.0015 * center
            )
    return {
        "lr": RATES[level],
        "level": level,
        "stale": stale,
        "best_step": BASE + EVERY * best,
        "best_loss": values[best],
        "converged": stop,
        "reduced": reduced,
        "reset": reset,
    }


class FairSlots:
    """Bound simultaneous working memory. New work queues behind existing tickets."""

    def __init__(self, n):
        self.condition = threading.Condition()
        self.next = 0
        self.available = n
        self.serving = 0

    @contextmanager
    def slot(self):
        with self.condition:
            ticket = self.next
            self.next += 1
            self.condition.wait_for(lambda: self.available and ticket == self.serving)
            self.serving += 1
            self.available -= 1
            self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                self.available += 1
                self.condition.notify_all()


@torch.inference_mode()
def primary(model, valid, lang, reader):
    model.eval()
    total = 0.0
    count = 0
    try:
        for i in range(valid.updates):
            batch = valid.batch(
                i * cp.UPDATE, seed("valid", lang, i) if reader else None
            )
            for x, y, p in microbatches(batch, "cuda"):
                with torch.autocast("cuda", dtype=torch.float16):
                    losses = F.cross_entropy(
                        model(x, p).flatten(0, 1), y.flatten(), reduction="none"
                    )
                total += losses.double().sum().item()
            count += int((batch[1] != -100).sum())
    finally:
        model.train()
    if count != 1024 * (77 if reader else 512):
        raise ValueError("validation count drift")
    return total / (count * math.log(2))


def config(run, pin):
    return {**run.metadata(BASE), "schema": "s2c-10m-v1", "parent": pin}


def offset(step):
    return step % BASE * cp.UPDATE


def restore_continuation(path, pin, config, baseline, model, opt, scaler):
    if cp.sha(path) != pin:
        raise ValueError("bad restart digest")
    data = torch.load(path, map_location="cpu", weights_only=True)
    history = data["scheduler"]["history"]
    step = BASE + (len(history) - 1) * EVERY
    policy = decision(history)
    if (
        data["config"] != config
        or history[0] != baseline
        or data["tokenizer"] != cp.TOKENIZER
        or data["state"] != cp.state_at(step).to_dict()
        or data["sampler"] != {"next_byte": offset(step)}
        or data["data_identity"] != cp.data_id(config)
        or data["scheduler"]["policy"] != policy
    ):
        raise ValueError("restart mismatch")
    model.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    scaler.load_state_dict(data["extra"]["scaler"])
    if any(g["lr"] != policy["lr"] for g in opt.param_groups):
        raise ValueError("restart LR mismatch")
    # All corruption is counter-based; shared process RNG is unused after setup.
    return history


class Schedule:
    def __init__(self, history, opt):
        self.history = history
        self.opt = opt
        self.policy = decision(history)

    def state_dict(self):
        return {"history": self.history, "policy": self.policy}

    def step(self):
        # Called by the common optimizer loop. LR changes only at validation.
        pass

    def observe(self, loss):
        self.history.append(loss)
        self.policy = decision(self.history)
        for group in self.opt.param_groups:
            group["lr"] = self.policy["lr"]


class Fit:
    def __init__(self, row, starts, streams):
        role, lang, start, _ = row["key"].split("-")
        run = cp.Run(role, lang, int(start), "fresh", BASE)
        self.run = run
        self.train, self.valid = streams[lang]
        self.model = Backbone(role).cuda()
        self.opt = torch.optim.AdamW(
            [
                {
                    "params": [p for p in self.model.parameters() if p.ndim == n],
                    "weight_decay": 0.1 if n == 2 else 0.0,
                }
                for n in (1, 2)
            ],
            lr=3e-4,
            betas=(0.9, 0.95),
            foreach=True,
        )
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        pin = row["checkpoints"][-1]["sha256"]
        self.config = config(run, pin)
        baseline = row["final"]["primary"]["bits_per_byte"]
        history = [baseline]
        resume = starts / (run.key + ".resume.pt")
        if resume.exists():
            history = restore_continuation(
                resume,
                resume.with_suffix(".sha256").read_text().strip(),
                self.config,
                baseline,
                self.model,
                self.opt,
                self.scaler,
            )
        else:
            cp.restore(
                run,
                starts / (run.key + ".pt"),
                BASE,
                pin,
                self.model,
                self.opt,
                torch.optim.lr_scheduler.LambdaLR(self.opt, warmup),
                self.scaler,
            )
        if any(g["lr"] != decision(history)["lr"] for g in self.opt.param_groups):
            raise ValueError("incorrect starting LR")
        self.scaler.set_growth_interval(1_000_000_000)
        self.schedule = Schedule(history, self.opt)
        self.step = BASE + (len(history) - 1) * EVERY
        self.stream = torch.cuda.Stream()

    def update(self):
        run = self.run
        key = (
            seed("train", run.language, run.role, run.seed, self.step)
            if run.role == "reader"
            else None
        )
        batch = self.train.batch(offset(self.step), key)
        loss = train_update(self.model, self.opt, self.schedule, self.scaler, batch)
        self.step += 1
        return loss

    def save(self, out, record):
        path = cp.checkpoint_path(out / self.run.key, self.step)
        if path.exists():
            raise FileExistsError(path)
        cp.save_checkpoint(
            path,
            model=self.model,
            optimizer=self.opt,
            state=cp.state_at(self.step),
            config=self.config,
            sampler_state={"next_byte": offset(self.step)},
            tokenizer_snapshot=cp.TOKENIZER,
            data_identity=cp.data_id(self.config),
            scheduler=self.schedule,
            extra={"scaler": self.scaler.state_dict()},
        )
        pin = cp.sha(path)
        header = {
            "key": self.run.key,
            "step": self.step,
            "size": path.stat().st_size,
            "sha256": pin,
            "record": record,
        }
        sys.stdout.buffer.write(json.dumps(header, allow_nan=False).encode() + b"\n")
        with path.open("rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer, 1 << 20)
        sys.stdout.buffer.flush()
        if sys.stdin.buffer.readline(66) != (pin + "\n").encode():
            raise RuntimeError("unverified save")
        path.unlink()


WINDOW = Path("reports/cognition/COG-EXP-020S2C-window1.json")


def handoff(starts, receipt=WINDOW):
    """Fail closed on a missing resume file; never substitute a step-610 start."""
    if (
        cp.sha(receipt)
        != "a9ae3f07a13a6ec835f7b5d4c40656dfa2a017d45cbc04937a89497fab163fbd"
    ):
        raise ValueError("wrong window receipt")
    for row in json.loads(receipt.read_bytes())["trajectories"]:
        key = row["key"]
        policy = decision(row["losses"])
        path = starts / (key + ".resume.pt")
        if (
            policy != row["policy"]
            or policy["converged"]
            or row["step"] != BASE + EVERY * (len(row["losses"]) - 1)
            or not path.is_file()
            or path.with_suffix(".sha256").read_text().strip() != row["latest_sha256"]
        ):
            raise ValueError("invalid extension state: " + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "starts", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument(
        "--extension",
        action="store_true",
        help="COG-J-081 only: require the verified window-one handoff",
    )
    args = parser.parse_args()
    if not 0 < args.seconds <= (43200 if args.extension else 21600):
        parser.error("invalid remaining time")
    if args.extension:
        handoff(args.starts)
    os.umask(0o077)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    begun = time.monotonic()
    deadline = begun + args.seconds
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("one T4 required")
    rows = json.loads(RECEIPT.read_bytes())["trajectories"]
    if {r["key"] for r in rows} != {
        f"{role}-{lang}-{seed}-fresh"
        for role in ("reader", "writer")
        for lang in ("en", "es")
        for seed in (11, 23, 47)
    } or len(rows) != 12:
        raise ValueError("matrix")
    streams = {}
    for lang in ("en", "es"):
        a, b = cp.Run("reader", lang, 11, "fresh", BASE).inputs(args.small)
        streams[lang] = Stream(a, BASE), Stream(b, 32)
    fits = [Fit(row, args.starts, streams) for row in rows]
    torch.cuda.synchronize()
    slots = FairSlots(3)
    transport = threading.Lock()
    abort = threading.Event()
    barrier = threading.Barrier(12, timeout=60)

    def log(event, **fields):
        print(
            json.dumps(dict(event=event, elapsed=time.monotonic() - begun, **fields)),
            file=sys.stderr,
            flush=True,
        )

    log(
        "ready",
        gpu=torch.cuda.get_device_name(),
        vram=torch.cuda.get_device_properties(0).total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seconds=args.seconds,
    )

    def worker(fit):
        run = fit.run
        try:
            with (
                torch.cuda.stream(fit.stream),
                torch.autocast("cuda", enabled=False, cache_enabled=False),
            ):
                barrier.wait()
                log("active", key=run.key, step=fit.step, stream=fit.stream.cuda_stream)
                while not abort.is_set() and not fit.schedule.policy["converged"]:
                    start = time.monotonic()
                    losses = []
                    lr = fit.schedule.policy["lr"]
                    for _ in range(EVERY // 5):
                        with slots.slot():
                            if abort.is_set() or time.monotonic() >= deadline:
                                return log("unfinished", key=run.key, step=fit.step)
                            losses.extend(fit.update() for _ in range(5))
                            fit.stream.synchronize()
                        if len(losses) % 25 == 0:
                            log(
                                "progress",
                                key=run.key,
                                step=fit.step,
                                mean_nats=mean(losses),
                                lr=lr,
                            )
                    duration = time.monotonic() - start
                    with slots.slot():
                        loss = primary(
                            fit.model, fit.valid, run.language, run.role == "reader"
                        )
                    fit.schedule.observe(loss)
                    record = {
                        "train_nats": mean(losses),
                        "validation": loss,
                        "used_lr": lr,
                        "train_wall_seconds": duration,
                        "policy": fit.schedule.policy,
                        "peak_reserved": torch.cuda.max_memory_reserved(),
                    }
                    log("check", key=run.key, step=fit.step, **record)
                    with transport:
                        if abort.is_set():
                            return
                        fit.save(args.out, record)
                    log("saved", key=run.key, step=fit.step)
                if fit.schedule.policy["converged"]:
                    log("converged", key=run.key, step=fit.step)
        except BaseException:
            abort.set()
            raise

    with sdpa_kernel(SDPBackend.MATH), ThreadPoolExecutor(max_workers=12) as pool:
        for task in as_completed([pool.submit(worker, f) for f in fits]):
            task.result()
    log("finished", steps={f.run.key: f.step for f in fits})


if __name__ == "__main__":
    main()
