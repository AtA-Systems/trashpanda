"""One bounded S2 trajectory. Run with PYTHONPATH=src python -m scripts.train_ms6_s2.

--small contains the automatic 10M files; --large is the nested full training
folder for fresh 100M only. Supply .bin, .ends and .json, not the article logs.
Use a new --out directory for each attempt. --seconds is the remaining wall
allowance, never a new allocation. The caller owns the cumulative ledger and
must bound the process and its storage transport externally as well.

stdout is a binary checkpoint channel: JSON line (key, step, size, sha256),
then exactly size bytes. Reply on stdin with the SHA-256 and newline only
after durable verification. Capture stderr as a private JSONL event log.
Use --resume FILE STEP SHA256 from a trusted receipt. Both 100M arms start
at the identical fresh 610 checkpoint; no 1B mode is provided.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import struct
import sys
import time
from bisect import bisect_right
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.bench_ms6_s2 import (
    BATCH,
    DEPTH,
    HEADS,
    LENGTH,
    MICRO,
    PARAMS,
    WIDTH,
    Model,
)
from trashpanda.cognition import s2_checkpoint as cp

RATES = {"reader": 59589, "writer": 58053}


def seed(*fields):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, ("S2-v1", *fields))).encode()).digest()[:8],
        "big",
    )


def span_mask(cuts, rng):
    # Randomize the alignment of each document's 11-byte grid. Retain
    # floor(length/11) slots even for the packer's minimum-capacity windows.
    slots = []
    for a, b in itertools.pairwise(cuts):
        n, slack = divmod(b - a, 11)
        start = a + rng.randrange(slack + 1)
        slots.extend(range(start, start + 11 * n, 11))
    return [i for start in rng.sample(slots, 7) for i in range(start, start + 11)]


class Stream:
    def __init__(self, paths, updates):
        binary, ends = paths
        data = bytearray(binary.read_bytes())
        self.ends = [x for (x,) in struct.iter_unpack("<q", ends.read_bytes())]
        if (
            len(data) != updates * cp.UPDATE
            or not self.ends
            or self.ends[-1] != len(data)
            or self.ends[0] <= 0
            or any(a >= b for a, b in zip(self.ends, self.ends[1:], strict=False))
        ):
            raise ValueError("bad packed stream")
        self.data = torch.frombuffer(data, dtype=torch.uint8)
        self.updates = updates

    def batch(self, offset, mask_seed=None):
        if offset % cp.UPDATE or not 0 <= offset < len(self.data):
            raise ValueError("invalid byte cursor")
        src = self.data[offset : offset + cp.UPDATE].long().view(BATCH, LENGTH)
        starts = torch.zeros_like(src)
        starts[:, 0] = 1
        idx = bisect_right(self.ends, offset)
        while self.ends[idx] < offset + cp.UPDATE:
            starts.view(-1)[self.ends[idx] - offset] = 1
            idx += 1
        positions = torch.arange(LENGTH).expand_as(src)
        positions = positions - (positions * starts).cummax(1).values
        if mask_seed is None:
            return src.roll(1, 1).masked_fill(starts.bool(), 256), src, positions
        choices = []
        for row, flags in enumerate(starts):
            cuts = flags.nonzero().flatten().tolist() + [LENGTH]
            choices.append(span_mask(cuts, random.Random(seed(mask_seed, row))))
        mask = torch.zeros_like(src, dtype=torch.bool).scatter_(
            1, torch.tensor(choices), True
        )
        return src.masked_fill(mask, 257), src.masked_fill(~mask, -100), positions


def layout(pos, causal):
    # Within a window, absolute index minus relative position is the
    # document start. No prefix scan or device-to-host transfer required.
    docs = torch.arange(pos.size(-1), device=pos.device) - pos
    mask = docs.unsqueeze(-1) == docs.unsqueeze(-2)
    return (mask.tril() if causal else mask).unsqueeze(1)


class Backbone(Model):
    """Same weights and blocks as calibration, with actual packed positions."""

    def __init__(self, role):
        super().__init__(role)
        self.causal = role == "writer"
        freq = 10000 ** (-torch.arange(0, WIDTH // HEADS, 2).float() / (WIDTH // HEADS))
        angle = torch.arange(LENGTH)[:, None] * freq
        self.cos, self.sin = angle.cos(), angle.sin()

    def forward(self, x, pos):
        mask = layout(pos, self.causal)
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        h = self.embed(x)
        for block in self.blocks:
            h = block(h, mask, cos, sin)
        return F.linear(self.norm(h), self.embed.weight).float()


def word_masks(stream, language):
    """Unicode word byte ranges by document. Do not call a window fragment a whole word."""
    complete = torch.zeros(len(stream.data), dtype=torch.bool)
    partial = torch.zeros_like(complete)
    whole = torch.zeros_like(complete)
    raw = stream.data.numpy().tobytes()
    start = 0
    words = [[] for _ in range(len(raw) // LENGTH)]
    for end in stream.ends:
        text = raw[start:end].decode("utf8", "surrogateescape")
        last = 0
        byte = start
        for match in re.finditer(r"\w+", text):
            byte += len(text[last : match.start()].encode("utf8", "surrogateescape"))
            stop = byte + len(match[0].encode("utf8"))
            last = match.end()
            if byte // LENGTH == (stop - 1) // LENGTH:
                words[byte // LENGTH].append((byte, stop))
            else:
                partial[byte:stop] = True
            byte = stop
        start = end
    for batch in range(stream.updates):
        _, y, _ = stream.batch(batch * cp.UPDATE, seed("valid", language, batch))
        masked = (y != -100).flatten().tolist()
        for row in range(BATCH):
            window = batch * BATCH + row
            spans = words[window]
            random.Random(seed("whole", language, window)).shuffle(spans)
            left = 77
            for a, b in spans:
                i = a - batch * cp.UPDATE
                group = complete if all(masked[i : i + b - a]) else partial
                group[a:b] = True
                if b - a <= left:
                    whole[a:b] = True
                    left -= b - a
    return tuple(x.view(-1, BATCH, LENGTH) for x in (complete, partial, whole))


def microbatches(batch, device):
    return zip(*(t.to(device).split(MICRO) for t in batch), strict=True)


def train_update(model, opt, scheduler, scaler, batch, device="cuda"):
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for x, y, pos in microbatches(batch, device):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x, pos).flatten(0, 1), y.flatten()) * (
                MICRO / BATCH
            )
        scaler.scale(loss).backward()
        total += loss.detach()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    result = total.item()
    if not math.isfinite(result):
        raise FloatingPointError("nonfinite training loss")
    scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    if scaler.get_scale() < scale:
        raise FloatingPointError("skipped optimizer update")
    scheduler.step()
    return result


@torch.inference_mode()
def validate(model, valid, lang, masks, check, device="cuda"):
    sums = {}
    counts = {}

    def add(name, loss, select):
        sums[name] = sums.get(name, 0.0) + loss[select].double().sum().item()
        counts[name] = counts.get(name, 0) + int(select.sum())

    def evaluate(batch):
        losses = []
        for x, y, pos in microbatches(batch, device):
            check()
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                losses.append(
                    F.cross_entropy(
                        model(x, pos).flatten(0, 1), y.flatten(), reduction="none"
                    ).view_as(y)
                )
        loss = torch.cat(losses).cpu()
        if not torch.isfinite(loss).all():
            raise FloatingPointError("nonfinite validation loss")
        return loss

    model.eval()
    for i in range(valid.updates):
        offset = i * cp.UPDATE
        batch = valid.batch(
            offset, seed("valid", lang, i) if masks is not None else None
        )
        loss = evaluate(batch)
        selected = batch[1] != -100
        add("primary", loss, selected)
        if masks is not None:
            complete, partial, whole = (t[i] for t in masks)
            add("complete_word", loss, complete & selected)
            add("partial_word", loss, partial & selected)
            src = valid.data[offset : offset + cp.UPDATE].long().view(BATCH, LENGTH)
            add(
                "whole_word_mask",
                evaluate(
                    (
                        src.masked_fill(whole, 257),
                        src.masked_fill(~whole, -100),
                        batch[2],
                    )
                ),
                whole,
            )
    model.train()
    return {
        k: {"bytes": n, "bits_per_byte": sums[k] / (n * math.log(2)) if n else None}
        for k, n in counts.items()
    }


def warmup(step):
    return min(1.0, (step + 1) / 100)


def execute(args):
    started = time.monotonic()
    deadline = started + args.seconds
    run = cp.Run(args.role, args.language, args.seed, args.arm, args.target)
    resume = None
    if args.resume:
        path, step, pin = args.resume
        step = int(step)
        run.metadata(step)
        if (
            not cp.due(step)
            or step >= run.target
            or not re.fullmatch("[a-f0-9]{64}", pin)
        ):
            raise ValueError("bad resume")
        resume = (Path(path), step, pin)
    elif run.target != cp.FORK:
        raise ValueError("100M requires verified resume")
    if not 0 < args.seconds <= (5400 if run.target == 610 else 79200):
        raise ValueError("invalid remaining allowance")

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("S2 wall allowance exhausted")

    def event(name, **fields):
        print(
            json.dumps(
                dict(
                    event=name,
                    key=run.key,
                    elapsed=time.monotonic() - started,
                    **fields,
                ),
                allow_nan=False,
            ),
            file=sys.stderr,
            flush=True,
        )

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("requires one T4")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    train_paths, valid_paths = run.inputs(args.small, args.large)
    train = Stream(train_paths, run.target if run.arm == "fresh" else cp.FORK)
    valid = Stream(valid_paths, 32)
    reader = run.role == "reader"
    masks = word_masks(valid, run.language) if reader else None
    torch.manual_seed(seed("init", run.role, run.language, run.seed))
    model = Backbone(run.role).cuda()
    if (
        sum(p.numel() for p in model.parameters()) != PARAMS
        or len(model.blocks) != DEPTH
    ):
        raise ValueError("architecture drift")
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim == n],
                "weight_decay": 0.1 if n == 2 else 0.0,
            }
            for n in (1, 2)
        ],
        lr=3e-4,
        betas=(0.9, 0.95),
        foreach=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, warmup)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    event(
        "start",
        target=run.target,
        resumed_step=resume[1] if resume else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        seconds=args.seconds,
    )
    transport = cp.stream_publisher(sys.stdout.buffer, sys.stdin.buffer)

    def fingerprint():
        from scripts.bench_ms6_s2 import digest
        from trashpanda.checkpoint import capture_rng_state

        return digest(
            (
                model.state_dict(),
                opt.state_dict(),
                scheduler.state_dict(),
                scaler.state_dict(),
                capture_rng_state(),
            )
        )

    def publish(key, step, path, digest):
        check()
        if step in (0, cp.FORK, cp.END):
            event(
                "validation",
                step=step,
                sha256=digest,
                metrics=validate(model, valid, run.language, masks, check),
            )
        check()
        t = time.monotonic()
        ack = transport(key, step, path, digest)
        event(
            "committed", step=step, sha256=digest, transfer_seconds=time.monotonic() - t
        )
        # The controller has verified durable storage. Bound VM scratch usage.
        if ack == digest:
            path.unlink()
        if args.restart_at_250 and step == 250:
            check()
            # Exit entirely before a controller restores the file to a new process.
            state = fingerprint()
            event("restart_requested", step=step, state=state, sha256=digest)
            print("RESTORE " + state, flush=True)
            raise SystemExit(75)
        check()
        return ack

    elapsed = 0.0
    updates = 0
    loss_sum = 0.0

    def update(step, offset):
        nonlocal elapsed, updates, loss_sum
        check()
        if updates == 0 and args.expected_state:
            actual = fingerprint()
            if actual != args.expected_state:
                raise ValueError("live restart state mismatch")
            event("restart_verified", step=step, state=actual)
        t = time.monotonic()
        mask_seed = (
            seed("train", run.language, run.role, run.seed, step) if reader else None
        )
        loss = train_update(
            model, opt, scheduler, scaler, train.batch(offset, mask_seed)
        )
        elapsed += time.monotonic() - t
        updates += 1
        loss_sum += loss
        if updates % 25 == 0 or step + 1 == run.target:
            rate = updates * cp.UPDATE / elapsed
            event(
                "progress",
                step=step + 1,
                attempt_updates=updates,
                source_bytes=updates * cp.UPDATE,
                mean_nats=loss_sum / updates,
                bytes_per_second=rate,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                training_flops=updates * cp.UPDATE * 78481152,
            )
            if updates == 100:
                event(
                    "projection",
                    outside_calibration=abs(rate / RATES[run.role] - 1) > 0.25,
                    remaining_training_seconds=(run.target - step - 1)
                    * cp.UPDATE
                    / rate,
                )
                if (
                    run.target - step - 1
                ) * cp.UPDATE / rate > deadline - time.monotonic():
                    raise TimeoutError("projected training exceeds allowance")
        return loss

    check()
    with sdpa_kernel(SDPBackend.MATH):
        cp.run_updates(
            run,
            args.out,
            small=args.small,
            large=args.large,
            model=model,
            optimizer=opt,
            scheduler=scheduler,
            scaler=scaler,
            update=update,
            publish=publish,
            resume=resume,
        )
    event("complete", step=run.target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, choices, kind in [
        ("role", ("reader", "writer"), str),
        ("language", ("en", "es"), str),
        ("seed", (11, 23, 47), int),
        ("arm", ("fresh", "repeat"), str),
        ("target", (610, 6100), int),
    ]:
        parser.add_argument("--" + name, choices=choices, type=kind, required=True)
    for name in ("small", "large", "out"):
        parser.add_argument("--" + name, type=Path, required=name != "large")
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--resume", nargs=3, metavar=("FILE", "STEP", "SHA256"))
    parser.add_argument(
        "--restart-at-250",
        action="store_true",
        help="exit 75 after dropping the first acknowledged full state, emitting RESTORE and the state digest on the checkpoint channel",
    )
    parser.add_argument(
        "--expected-state",
        help="require the restored training state to match before taking another update",
    )
    args = parser.parse_args()
    if args.restart_at_250 and (args.resume or args.target != 610):
        parser.error("restart check requires a new 10M trajectory")
    if args.expected_state and not args.resume:
        parser.error("expected state requires resume")
    os.umask(0o077)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    execute(args)


if __name__ == "__main__":
    main()
