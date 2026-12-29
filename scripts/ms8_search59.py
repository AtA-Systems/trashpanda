"""Cumulative FP32 pruning against an immutable stock development trace."""

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from . import ms8_baseline58 as base
from . import ms8_trace58 as trace
from .ms8_prune58 import Pruner

STOCK = Path("reports/cognition/COG-EXP-058-stock.json")
TRACE = Path("runs/tp8-baseline58-a1/private.jsonl")
PROMPTS = Path("runs/mbpp58/dev.json")
PIN = "61b66ee8834c2d2206348b31218fead789f133962fe91b5bf36472b1c4f15315"
SIZE = 313786368
LIMIT = 262144
ROUNDS = 24
TRIALS = 512


def plan():
    return {
        "baseline": PIN,
        "stock": base.plan(),
        "size": SIZE,
        "window": LIMIT,
        "rounds": ROUNDS,
        "trials": TRIALS,
        "screen_s": 900,
        "reserve_s": 600,
        "bits": "little",
    }


def reference():
    raw = STOCK.read_bytes()
    if base.sha(raw) != PIN or base.sha(PROMPTS.read_bytes()) != base.PROMPTS:
        raise ValueError("baseline pin")
    receipt = json.loads(raw)
    pairs = json.loads(PROMPTS.read_bytes())
    data = TRACE.read_bytes()
    if base.sha(data) != receipt["private_sha256"] or not 0 < receipt["passed"] < 120:
        raise ValueError("trace pin")
    _, rows, _ = base.validate(data, [k for k, _ in pairs])
    for r, v in zip(rows, receipt["tasks"], strict=True):
        if (
            r["id"] != v["id"]
            or base.sha(base.encode(r["tokens"])) != v["token_sha256"]
        ):
            raise ValueError("answer pin")
    return [q for _, q in pairs], [r["tokens"] for r in rows]


def parts(ids, size=SIZE):
    if (
        size % 32
        or ids.dtype != torch.long
        or ids.ndim != 1
        or (ids < 0).any()
        or (ids >= size).any()
    ):
        raise ValueError("mask layout")
    bits = np.zeros(size, dtype=np.uint8)
    bits[ids.numpy()] = 1
    if int(bits.sum()) != len(ids):
        raise ValueError("duplicate zeros")
    return [
        zlib.compress(chunk.tobytes(), 1)
        for chunk in np.split(np.packbits(bits, bitorder="little"), 4)
    ]


def unpack(chunks, size=SIZE):
    if len(chunks) != 4 or size % 32:
        raise ValueError("parts")
    raw = []
    for blob in chunks:
        decoder = zlib.decompressobj()
        data = decoder.decompress(blob, size // 32 + 1)
        if len(data) != size // 32 or not decoder.eof or decoder.unused_data:
            raise ValueError("mask bytes")
        raw.append(data)
    return torch.from_numpy(
        np.flatnonzero(
            np.unpackbits(
                np.frombuffer(b"".join(raw), dtype=np.uint8), bitorder="little"
            )
        )
    )


def search_window(pruner, replay, queue, width, until, max_trials=TRIALS):
    """Provisional zeros only. Rejected groups shrink; successful groups grow."""
    log = []
    kept = []
    values = []
    cursor = 0
    while cursor < len(queue) and len(log) < max_trials and time.time() < until:
        trial = queue[cursor : cursor + width]
        n = len(trial)
        old = pruner.zero(trial)
        try:
            ok, checked = replay.check()
            if ok and checked != 120:
                raise ValueError("partial acceptance")
        except BaseException:
            pruner.restore(trial, old)
            raise
        log.append([n, checked, ok])
        if ok:
            kept.append(trial)
            values.append(old)
            cursor += n
            width = min(LIMIT, n * 2)
        else:
            pruner.restore(trial, old)
            if n == 1:
                cursor += 1
            width = max(1, n // 2)
        if len(log) % 16 == 0:
            print(
                f"trial {len(log)}, inspected {cursor}, provisional {sum(map(len, kept))}",
                file=sys.stderr,
                flush=True,
            )
    if not kept:
        return queue[:0], torch.empty(0, dtype=torch.float32), cursor, width, log
    return torch.cat(kept), torch.cat(values), cursor, width, log


def confirm(p, ids, old, delta, values, answers, generate):
    if not len(delta):
        return ids, old, "empty"
    generated = generate()
    if len(generated) != len(answers):
        p.restore(delta, values)
        raise ValueError("partial generation")
    if generated != answers:
        p.restore(delta, values)
        return ids, old, "rollback"
    return torch.cat((ids, delta)), torch.cat((old, values)), "verified"


def run(directory, checkpoint, stop_at):
    import transformers

    start = time.monotonic()
    base.configure()
    prompts, answers = reference()
    model, tok = base.stock.load("fp32")
    env = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    header = json.loads(STOCK.read_bytes())["header"]
    if any(header[k] != v for k, v in env.items()):
        raise ValueError("runtime drift")
    inputs = trace.inputs(tok, prompts)
    if base.sha(base.encode(inputs)) != base.INPUTS or tok.eos_token_id != base.EOS:
        raise ValueError("inputs")
    p = Pruner(model)
    ids = torch.empty(0, dtype=torch.long)
    old = torch.empty(0, dtype=torch.float32)
    if p.size != SIZE or len(p.weights) != 72 or p.audit(ids, old) != base.BASE:
        raise ValueError("initial model")
    replay = trace.Replay(model, inputs, answers)
    drift = replay.calibrate()
    if replay.check() != (True, 120):
        raise ValueError("unstable screen")
    print(f"calibrated, {drift} differing positions", file=sys.stderr, flush=True)
    records = {}
    width = LIMIT
    skip = 0
    for step in range(1, ROUNDS + 1):
        if time.time() + 660 >= stop_at:
            break
        begin = time.monotonic()
        # Move beyond rejected live candidates rather than resetting at every round.
        ranked = p.rank(replay.activity(), LIMIT + skip)
        queue = ranked[skip:]
        if not len(queue):
            break
        until = min(stop_at - 600, time.time() + 900)
        delta, values, cursor, width, log = search_window(
            p, replay, queue, width, until
        )
        if not log:
            raise TimeoutError("no screen budget")
        print(
            f"round {step} screen done, {len(delta)} provisional zeros",
            file=sys.stderr,
            flush=True,
        )
        generated = []

        def regenerate(logged=generated):
            output = trace.generate(model, tok, prompts)
            logged.append(base.sha(base.encode(output)))
            return output

        ids, old, status = confirm(
            p,
            ids,
            old,
            delta,
            values,
            answers,
            regenerate,
        )
        skip += cursor - (len(delta) if status == "verified" else 0)
        if status == "rollback":
            width = max(1, len(delta) // 2)
        if p.audit(ids, old) != base.BASE or replay.check() != (True, 120):
            raise ValueError("cumulative identity")
        folder = directory / str(step)
        folder.mkdir(parents=True, exist_ok=False)
        blobs = parts(ids)
        received = []
        for j, blob in enumerate(blobs):
            path = folder / f"part{j}.bin"
            path.write_bytes(blob)
            recovered = checkpoint(step, j, path)
            if recovered != blob:
                raise ValueError("checkpoint round trip")
            received.append(recovered)
        if not torch.equal(unpack(received), ids.sort().values):
            raise ValueError("mask round trip")
        records[str(step)] = {
            "changed": len(ids),
            "generated_sha": generated[0] if generated else None,
            "status": status,
            "candidate": len(delta),
            "consumed": cursor,
            "skip": skip,
            "trials": log,
            "seconds": time.monotonic() - begin,
            "parts": [base.sha(b) for b in blobs],
            "base": base.BASE,
            "queue_sha": base.sha(queue.numpy().tobytes()),
        }
        print(
            f"round {step} {status}, {len(ids)} cumulative zeros, {len(log)} trials",
            file=sys.stderr,
            flush=True,
        )
        if skip >= LIMIT:
            break
    if not records or time.time() >= stop_at:
        raise TimeoutError("search budget")
    return {
        "plan": plan(),
        "runtime": env,
        "layout": p.layout(),
        "drift": drift,
        "records": records,
        "peak": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def verify(folder):
    result = json.loads((folder / "result.json").read_bytes())
    if result["plan"] != plan() or not 1 <= len(result["records"]) <= ROUNDS:
        raise ValueError("plan")
    expected = base.sha(base.encode(reference()[1]))
    previous = torch.empty(0, dtype=torch.long)
    skip = 0
    for step in range(1, len(result["records"]) + 1):
        row = result["records"][str(step)]
        chunks = [(folder / str(step) / f"part{i}.bin").read_bytes() for i in range(4)]
        if [base.sha(x) for x in chunks] != row["parts"] or row["base"] != base.BASE:
            raise ValueError("receipt")
        current = unpack(chunks)
        if (
            len(current) != row["changed"]
            or not np.isin(previous.numpy(), current.numpy(), assume_unique=True).all()
        ):
            raise ValueError("cumulative mask")
        trials = row["trials"]
        count = sum(n for n, _, ok in trials if ok)
        consumed = count + sum(1 for n, _, ok in trials if not ok and n == 1)
        passed = row["status"] == "verified"
        if (row["generated_sha"] == expected) != passed or (
            row["generated_sha"] is None
        ) != (count == 0):
            raise ValueError("greedy trace identity")
        skip += consumed - (count if passed else 0)
        if (
            not 1 <= len(trials) <= TRIALS
            or any(
                type(ok) is not bool
                or not 1 <= n <= LIMIT
                or not 4 <= k <= 120
                or k % 4
                or (ok and k != 120)
                for n, k, ok in trials
            )
            or row["status"] not in ("verified", "rollback", "empty")
            or (row["status"] == "empty") != (count == 0)
            or row["candidate"] != count
            or consumed != row["consumed"]
            or row["skip"] != skip
            or len(current) != len(previous) + (count if passed else 0)
        ):
            raise ValueError("trial accounting")
        previous = current
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2, allow_nan=False))
