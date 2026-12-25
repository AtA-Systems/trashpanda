"""Original HumanEval check(candidate), entirely inside CPython/WASI.

From the repository root (only setup needs network):
    python3 scripts/ms8_wasi.py setup
    uv run --no-project --with wasmtime==51.0.0 --with pytest python -m pytest -q tests/test_ms8_wasi.py

Pass Path('runs/ms8-wasi') as assets. Setup downloads the *target* archive,
not _build-python. Its SHA-256 is the GitHub release asset digest. Grade never
fetches anything or falls back to native Python. A verified module and private
stdlib are reused in-process; each call gets a fresh store. Setup/configuration
errors propagate, not candidate failures.

Trust boundary: Wasmtime and the pinned distribution, not Python restrictions.
Guest code shares an interpreter with check, so this isolates the host but does
not make verdicts tamper-proof. WASI has a reduced stdlib, no blocking polls,
and different performance from native CPython. The epoch deadline bounds guest
execution, not compilation/setup or time inside a host syscall.
"""

import argparse
import hashlib
import io
import keyword
import secrets
import tempfile
import threading
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

ASSETS = Path("runs/ms8-wasi")
_URL = (
    "https://github.com/brettcannon/cpython-wasi-build/releases/download/"
    "v3.15.3/python-3.15.3-wasi_sdk-33.zip"
)
_SHA256 = "5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09"
_ARCHIVE = "python.zip"
_MEMORY = 128 << 20
_OUTPUT = 64 << 10
_FUEL = 30_000_000_000
_SECONDS = 10
_LOCK = threading.Lock()


def _verified(data: bytes) -> bytes:
    if hashlib.sha256(data).hexdigest() != _SHA256:
        raise ValueError("CPython WASI SHA-256 mismatch")
    return data


def setup(assets: Path = ASSETS) -> None:
    """Install the verified WASI archive atomically. No host binaries needed."""
    assets.mkdir(parents=True, exist_ok=True)
    target = assets / _ARCHIVE
    if target.exists():
        _verified(target.read_bytes())
        return
    with urllib.request.urlopen(_URL, timeout=60) as response:
        data = _verified(response.read(20 << 20))
    with tempfile.TemporaryDirectory(dir=assets) as staging:
        archive = Path(staging) / _ARCHIVE
        archive.write_bytes(data)
        archive.replace(target)


@lru_cache(maxsize=1)
def _runtime(assets: Path):
    import wasmtime as w

    config = w.Config()
    config.consume_fuel = True
    config.epoch_interruption = True
    config.cranelift_opt_level = "none"
    engine = w.Engine(config)
    root = tempfile.TemporaryDirectory()
    # Never preopen the caller's directory or trust a previously unpacked tree.
    data = _verified((assets / _ARCHIVE).read_bytes())
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        module = w.Module(engine, archive.read("python.wasm"))
        archive.extractall(
            root.name, [n for n in archive.namelist() if n.startswith("lib/")]
        )
    linker = w.Linker(engine)
    linker.define_wasi()
    # Epoch checks cannot interrupt a sleeping host poll. No sockets either.
    linker.allow_shadowing = True
    for item in module.imports:
        if item.name == "poll_oneoff" or item.name.startswith("sock_"):
            linker.define_func(
                item.module, item.name, item.type, lambda *_: 52
            )  # ENOSYS
    return engine, module, linker, root


# Fixed -c program, never interpolated. Require both an exit code and a
# per-call completion marker: an incidental os._exit cannot report success.
# This is framing, not authentication against malicious guest introspection.
_DRIVER = """
import os, sys

def run(source, tests, entry, marker, write, finish):
    scope = {"__name__": "__main__"}
    try:
        exec(compile(source, "<candidate>", "exec"), scope)
        exec(compile(tests, "<tests>", "exec"), scope)
        scope["check"](scope[entry])
    except SyntaxError:
        status = 41
    except AssertionError:
        status = 42
    except BaseException:
        status = 43
    else:
        status = 44
    write(1, marker.encode('ascii'))
    finish(status)

run(*sys.argv[1:], os.write, os._exit)
"""
_RESULTS = {41: "syntax", 42: "assertion", 43: "runtime", 44: "pass"}


def grade(source: str, tests: str, entry_point: str, assets: Path) -> str:
    """Grade complete source against original tests defining check(candidate)."""
    import wasmtime as w

    if not entry_point.isidentifier() or keyword.iskeyword(entry_point):
        return "runtime"
    if len(source) + len(tests) + len(entry_point) > 1 << 20:
        return "runtime"
    if "\0" in source or "\0" in tests:
        return "syntax"
    try:
        source.encode("utf-8")
        tests.encode("utf-8")
    except UnicodeEncodeError:
        return "syntax"
    # Epoch is engine-wide: never interrupt another grade or reuse a live timer.
    with _LOCK:
        engine, module, linker, root = _runtime(assets.resolve())
        with w.Store(engine) as store:
            store.set_limits(memory_size=_MEMORY, instances=1, memories=1)
            store.set_fuel(_FUEL)
            store.set_epoch_deadline(1)
            marker = secrets.token_hex(16)
            completed = False
            remaining = _OUTPUT + len(marker)

            def discard(chunk):
                nonlocal remaining, completed
                remaining -= len(chunk)
                if chunk == marker.encode("ascii"):
                    completed = True
                if remaining < 0:
                    engine.increment_epoch()
                return len(chunk)

            wasi = w.WasiConfig()
            wasi.argv = [
                "/python.wasm",
                "-I",
                "-B",
                "-S",
                "-u",
                "-c",
                _DRIVER,
                source,
                tests,
                entry_point,
                marker,
            ]
            wasi.stdout_custom = discard
            wasi.stderr_custom = discard
            wasi.preopen_dir(root.name, "/usr/local", fs_mutable=False)
            store.set_wasi(wasi)
            start = linker.instantiate(store, module).exports(store)["_start"]
            timer = threading.Timer(_SECONDS, engine.increment_epoch)
            timer.start()
            try:
                start(store)
            except w.ExitTrap as exc:
                if completed and remaining >= 0:
                    return _RESULTS.get(exc.code, "runtime")
                return "runtime"
            except w.Trap as exc:
                if remaining >= 0 and exc.trap_code in (
                    w.TrapCode.OUT_OF_FUEL,
                    w.TrapCode.INTERRUPT,
                ):
                    return "timeout"
                return "runtime"
            finally:
                timer.cancel()
                timer.join()
            return "runtime"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup"])
    parser.add_argument("--assets", type=Path, default=ASSETS)
    setup(parser.parse_args().assets)
