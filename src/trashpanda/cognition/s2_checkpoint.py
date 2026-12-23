"""S2 update boundaries. A worker never advances past an unacknowledged save.

Use run_updates with initialized model/optimizer/scheduler/scaler and a transport
callback. The update callback takes (zero-based step, source byte offset), runs
four microbatches and one optimizer/scaler/scheduler update, then returns loss.
Masks must be derived from the trajectory and absolute step, not the byte offset.
The transport owns durable storage; no cloud credentials belong on the worker.
"""

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch

from trashpanda.checkpoint import (
    TrainingState,
    checkpoint_path,
    restore_rng_state,
    save_checkpoint,
)

FORK, END, PERIOD = 610, 6100, 250
UPDATE = 32 * 512
TOKENIZER = {"kind": "utf8-bytes", "bos": 256, "mask": 257}
# SHA-256 of the actual automatic-branch manifests, which in turn pin .bin and .ends.
PINS = {
    "en": (
        "9a9264d64d29f770cb1d2953716dcb84d1780b59718a24d0a490c43274a2becb",
        "a4ab2e561c8fa47ce302556667ab832b9208dec74f839f7ee4e1fe7c24c45aab",
        "721a864079e8d867f07f35cd9d58a6da1dfd4c84dc2dea9013ec91391f9ac6f0",
    ),
    "es": (
        "7abc6687892be23c38a3e1b0dcc0528520ed12e45245bbf7ac8cd214ecf2ee66",
        "44e2cf10d76ea1f3f731dcc575b2ae8a618706a550cce90869b1c566cc2955e8",
        "3181c91d218abb8602c69579d3f14773f9f44a0ec4d2ff8b64950683ace9e987",
    ),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Run:
    role: str
    language: str
    seed: int
    arm: str
    target: int

    def __post_init__(self):
        if (
            self.role not in ("reader", "writer")
            or self.language not in PINS
            or type(self.seed) is not int
            or self.seed not in (11, 23, 47)
            or self.arm not in ("fresh", "repeat")
            or type(self.target) is not int
            or self.target not in (FORK, END)
            or (self.target == FORK and self.arm != "fresh")
        ):
            raise ValueError("unsupported S2 trajectory")

    @property
    def key(self):
        return f"{self.role}-{self.language}-{self.seed}-{self.arm}"

    def offset(self, step):
        return (step % FORK if self.arm == "repeat" else step) * UPDATE

    def inputs(self, small, large=None):
        """Return the actual paths to use, after verifying identities before loading."""
        lang = self.language

        def verify(folder, split, pin):
            stem = Path(folder) / f"{lang}.{split}"
            raw = Path(f"{stem}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != pin:
                raise ValueError("wrong S2 manifest")
            meta = json.loads(raw)
            paths = tuple(Path(f"{stem}.{ext}") for ext in ("bin", "ends"))
            if (
                sha(paths[0]) != meta["bin_sha256"]
                or sha(paths[1]) != meta["ends_sha256"]
            ):
                raise ValueError("changed S2 stream or boundaries")
            return paths

        train, valid, full = PINS[lang]
        a = verify(small, "train", train)
        b = verify(small, "valid", valid)
        if self.target == END and self.arm == "fresh":
            if large is None:
                raise ValueError("missing fresh extension")
            extended = verify(large, "train", full)
            for prefix, path in zip(a, extended, strict=True):
                with path.open("rb") as f:
                    if f.read(prefix.stat().st_size) != prefix.read_bytes():
                        raise ValueError("prefix changed")
            a = extended
        return a, b

    def metadata(self, step):
        # Both extensions must load the very same fresh 610-step snapshot.
        if (
            type(step) is not int
            or not 0 <= step <= self.target
            or (self.target == END and step < FORK)
        ):
            raise ValueError("wrong checkpoint tier")
        key = (
            self.key
            if step > FORK
            else f"{self.role}-{self.language}-{self.seed}-fresh"
        )
        pins = PINS[self.language][: 3 if step > FORK and self.arm == "fresh" else 2]
        return {
            "schema": "s2-acquisition-v1",
            "key": key,
            "manifests": pins,
            "bytes_per_update": UPDATE,
        }


def due(step):
    return (
        step in (0, FORK, END) or (step if step < FORK else step - FORK) % PERIOD == 0
    )


def cursor(step, config):
    return {
        "step": step,
        "next_byte": (step % FORK if config["key"].endswith("-repeat") else step)
        * UPDATE,
    }


def state_at(step):
    return TrainingState(
        update_step=step, consumed_tokens=step * UPDATE, micro_steps=step * 4
    )


def data_id(config):
    return hashlib.sha256(json.dumps(config["manifests"]).encode()).hexdigest()


def restore(run, path, step, expected_sha, model, optimizer, scheduler, scaler):
    config = run.metadata(step)
    if not due(step) or sha(path) != expected_sha:
        raise ValueError("invalid checkpoint step or digest")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload.get("format") != "trashpanda.checkpoint.v1"
        or payload.get("config") != config
        or payload.get("tokenizer") != TOKENIZER
        or payload.get("state") != state_at(step).to_dict()
        or payload.get("sampler") != cursor(step, config)
        or payload.get("data_identity") != data_id(config)
        or len(payload["rng"]["cuda"]) != torch.cuda.device_count()
        or payload["scheduler"] is None
        or "scaler" not in payload["extra"]
    ):
        raise ValueError("checkpoint does not belong to this trajectory")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    scaler.load_state_dict(payload["extra"]["scaler"])
    restore_rng_state(payload["rng"])


def stream_publisher(output, replies):
    """Bind a dedicated binary channel to a controller; keep progress on stderr."""

    def publish(key, step, path, digest):
        header = {
            "key": key,
            "step": step,
            "size": path.stat().st_size,
            "sha256": digest,
        }
        output.write(json.dumps(header).encode() + b"\n")
        with path.open("rb") as source:
            shutil.copyfileobj(source, output, length=1 << 20)
        output.flush()
        if replies.readline(66) != (digest + "\n").encode():
            raise RuntimeError("controller did not verify checkpoint")
        return digest

    return publish


def run_updates(
    run,
    folder,
    *,
    small,
    model,
    optimizer,
    scheduler,
    scaler,
    update,
    publish,
    large=None,
    resume=None,
):
    """Resume from (path, step, trusted SHA-256), or initialize a new 10M start.

    publish(key, step, file, digest) returns the digest only after durable read-back.
    An exception or a bad receipt stops the loop with the local checkpoint intact.
    """
    run.inputs(small, large)
    if scheduler is None or scaler is None:
        raise ValueError("scheduler and loss scaler required")

    def save(step):
        config = run.metadata(step)
        path = checkpoint_path(Path(folder) / run.key, step)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            state=state_at(step),
            config=config,
            sampler_state=cursor(step, config),
            tokenizer_snapshot=TOKENIZER,
            data_identity=data_id(config),
            extra={"scaler": scaler.state_dict()},
        )
        digest = sha(path)
        if publish(run.key, step, path, digest) != digest:
            raise RuntimeError("checkpoint not acknowledged")

    if resume is None:
        if run.target != FORK:
            raise ValueError("100M requires a verified 610-step fork or later resume")
        step = 0
        save(step)
    else:
        path, step, pin = resume
        restore(run, Path(path), step, pin, model, optimizer, scheduler, scaler)
    while step < run.target:
        scale = scaler.get_scale()
        loss = update(step, run.offset(step))
        if not math.isfinite(loss) or scaler.get_scale() < scale:
            raise FloatingPointError("nonfinite or skipped update")
        step += 1
        if due(step):
            save(step)
    return step
