"""One synthetic S2 T4 calibration; no downloads, credentials or persistent weights."""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BATCH, LENGTH, MICRO = 32, 512, 8
WIDTH, HEADS, DEPTH = 384, 6, 6
WARM, STEPS, WINDOW = 5, 125, 25
PARAMS = 10_720_896
ROLES = ("reader", "writer")


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.RMSNorm(WIDTH, eps=1e-5),
            nn.Linear(WIDTH, WIDTH * 4, bias=False),
            nn.GELU(),
            nn.Linear(WIDTH * 4, WIDTH, bias=False),
        )

    def forward(self, x, mask, cos, sin):
        q, k, v = (
            self.qkv(self.norm(x))
            .view(len(x), LENGTH, 3, HEADS, -1)
            .transpose(1, 3)
            .unbind(2)
        )
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        h = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=mask
        )
        x = x + self.out(h.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, role):
        super().__init__()
        self.embed = nn.Embedding(258, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-5)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
        pos = torch.arange(LENGTH)
        freq = 10000 ** (-torch.arange(0, WIDTH // HEADS, 2).float() / (WIDTH // HEADS))
        angle = (pos % 256)[:, None] * freq
        mask = pos[:, None] // 256 == pos // 256
        self.register_buffer(
            "mask", mask.tril() if role == "writer" else mask, persistent=False
        )
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, inputs, targets):
        x = self.embed(inputs)
        for block in self.blocks:
            x = block(x, self.mask, self.cos, self.sin)
        logits = F.linear(self.norm(x), self.embed.weight)
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


def fixture(role, step):
    """Two independent artificial 256-byte documents per window."""
    rng = torch.Generator().manual_seed(11 + step)
    src = torch.randint(256, (BATCH, LENGTH), generator=rng)
    if role == "writer":
        inputs = src.roll(1, 1)
        inputs[:, ::256] = 256
        return inputs, src
    # Seven 11-byte spans in distinct 64-byte regions, never across documents.
    regions = torch.rand(BATCH, 8, generator=rng).argsort(1)[:, :7]
    start = regions * 64 + torch.randint(54, regions.shape, generator=rng)
    idx = (start.unsqueeze(-1) + torch.arange(11)).flatten(1)
    mask = torch.zeros_like(src, dtype=torch.bool).scatter_(1, idx, True)
    return src.masked_fill(mask, 257), src.masked_fill(~mask, -100)


def digest(state):
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            h.update(str((item.dtype, item.shape)).encode())
            h.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for k in sorted(item):
                add(k)
                add(item[k])
        elif isinstance(item, (tuple, list)):
            for x in item:
                add(x)
        else:
            h.update(repr(item).encode() + b"\0")

    add(state)
    return h.hexdigest()


class Trial:
    def __init__(self, role):
        torch.manual_seed(11)
        self.role = role
        self.step = 0
        self.model = Model(role).cuda()
        if sum(p.numel() for p in self.model.parameters()) != PARAMS:
            raise ValueError("architecture drift")
        params = list(self.model.parameters())
        self.opt = torch.optim.AdamW(
            [
                {
                    "params": [p for p in params if p.ndim == n],
                    "weight_decay": 0.1 if n == 2 else 0.0,
                }
                for n in (1, 2)
            ],
            lr=3e-4,
            betas=(0.9, 0.95),
            foreach=True,
        )
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    def state(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "role": self.role,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        }

    def restore(self, state):
        if state["role"] != self.role:
            raise ValueError("wrong role")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])

    def update(self):
        x, y = (t.cuda() for t in fixture(self.role, self.step))
        for group in self.opt.param_groups:
            group["lr"] = 3e-4 * min(1, (self.step + 1) / 100)
        self.opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device="cuda")
        for a, b in zip(x.split(MICRO), y.split(MICRO), strict=True):
            with torch.autocast("cuda", dtype=torch.float16):
                part = self.model(a, b) * (MICRO / BATCH)
            self.scaler.scale(part).backward()
            loss += part.detach()
        self.scaler.unscale_(self.opt)
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        scale = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.scaler.get_scale() < scale or not math.isfinite(loss.item()):
            raise FloatingPointError("skipped or nonfinite step")
        self.step += 1
        return loss.item()


def measure(role):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trial = Trial(role)
    with torch.no_grad():
        x, y = (t[:MICRO].cuda() for t in fixture(role, 0))
        fp32 = trial.model(x, y).item()
        with torch.autocast("cuda", dtype=torch.float16):
            fp16 = trial.model(x, y).item()
    if not math.isclose(fp16, fp32, rel_tol=0.005):
        raise ValueError("initial loss parity")
    for _ in range(WARM):
        trial.update()
    seconds = []
    for _ in range(STEPS // WINDOW):
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(WINDOW):
            loss = trial.update()
        torch.cuda.synchronize()
        seconds.append(time.monotonic() - start)
        print(role, trial.step, seconds[-1], loss, flush=True)
    start = time.monotonic()
    buf = io.BytesIO()
    torch.save(trial.state(), buf)
    save_s = time.monotonic() - start
    # No persistent VM files: transfer the synthetic state through a local pipe.
    ref_loss = trial.update()
    expected = digest(trial.state())
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    del trial
    torch.cuda.empty_cache()
    start = time.monotonic()
    child = subprocess.run(
        [sys.executable, __file__, "--replay", role],
        input=buf.getvalue(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=75,
    )
    replay_s = time.monotonic() - start
    actual = json.loads(child.stdout)
    if actual != {"loss": ref_loss, "digest": expected}:
        raise ValueError("restart mismatch")
    return {
        "role": role,
        "fp32_loss": fp32,
        "fp16_loss": fp16,
        "last_loss": loss,
        "window_seconds": seconds,
        "peak_allocated": peak,
        "peak_reserved": reserved,
        "state_bytes": buf.tell(),
        "serialize_s": save_s,
        "child_s": replay_s,
        "reference": expected,
        "replayed": actual["digest"],
        "next_loss": ref_loss,
        "skips": 0,
        "bytes_per_s": BATCH * LENGTH * STEPS / sum(seconds),
    }


def verify(data):
    if data["script_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("wrong runner revision")
    if (
        "T4" not in data["gpu"]
        or data["parameters"] != PARAMS
        or data["config"] != [BATCH, LENGTH, MICRO, WARM, STEPS, WINDOW]
    ):
        raise ValueError("wrong configuration")
    if [r["role"] for r in data["results"]] != list(ROLES):
        raise ValueError("incomplete")
    for r in data["results"]:
        times = r["window_seconds"]
        if len(times) != STEPS // WINDOW or not all(
            math.isfinite(t) and t > 0 for t in times
        ):
            raise ValueError("invalid windows")
        if not math.isclose(BATCH * LENGTH * STEPS / sum(times), r["bytes_per_s"]):
            raise ValueError("throughput")
        if r["reference"] != r["replayed"] or len(r["reference"]) != 64 or r["skips"]:
            raise ValueError("replay or overflow")
        if not math.isclose(r["fp16_loss"], r["fp32_loss"], rel_tol=0.005):
            raise ValueError("loss parity")
        if (
            not 0
            < r["peak_allocated"]
            <= r["peak_reserved"]
            < data["device_bytes"] * 0.9
        ):
            raise ValueError("memory headroom")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--replay", choices=ROLES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
        print("S2 calibration arithmetic, configuration and restart receipts verified")
        return
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gpu = torch.cuda.get_device_properties(0)
    if "T4" not in gpu.name or (gpu.major, gpu.minor) != (7, 5):
        raise ValueError("expected T4")
    with sdpa_kernel(SDPBackend.MATH):
        if args.replay:
            trial = Trial(args.replay)
            trial.restore(
                torch.load(
                    io.BytesIO(sys.stdin.buffer.read()),
                    map_location="cpu",
                    weights_only=True,
                )
            )
            print(json.dumps({"loss": trial.update(), "digest": digest(trial.state())}))
            return
        data = {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": gpu.name,
            "device_bytes": gpu.total_memory,
            "python": platform.python_version(),
            "parameters": PARAMS,
            "config": [BATCH, LENGTH, MICRO, WARM, STEPS, WINDOW],
            "results": [],
        }
        print("DEVICE", json.dumps(data), flush=True)
        for role in ROLES:
            data["results"].append(measure(role))
            print("MEASURED", json.dumps(data["results"][-1]), flush=True)
        print("RECEIPT", json.dumps(data, allow_nan=False), flush=True)
        verify(data)


if __name__ == "__main__":
    main()
