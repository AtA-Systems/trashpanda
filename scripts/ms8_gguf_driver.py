"""COG-EXP-035: controlled driver lookup before the unchanged placement test."""

import subprocess
import sys
from pathlib import Path

if __package__:
    from . import ms8_gguf as g
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ms8_gguf as g

DIRS = ("/usr/lib64-nvidia", "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu")


def trusted(path):
    for item in (path, path.resolve(strict=True)):
        for part in (item, *item.parents):
            info = part.stat()
            g.require(
                info.st_uid == 0 and not info.st_mode & 0o022, "unsafe driver path"
            )


def driver_dirs():
    dirs = []
    for lib in ("libnvidia-ml.so.1", "libcuda.so.1"):
        for name in DIRS:
            path = Path(name) / lib
            if path.is_file():
                trusted(path)
                if name not in dirs:
                    dirs.append(name)
                break
        else:
            raise ValueError(f"missing trusted {lib}")
    return ":".join(dirs)


def probe():
    g.require("LD_LIBRARY_PATH" not in g.BASE_ENV, "expected clean baseline")
    try:
        baseline = g.gpu()
        code = 0
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 12:
            raise
        baseline, code = None, 12
    print(f"baseline_exit={code}", file=sys.stderr, flush=True)
    g.BASE_ENV["LD_LIBRARY_PATH"] = driver_dirs()
    print("trusted_paths", g.BASE_ENV["LD_LIBRARY_PATH"], file=sys.stderr, flush=True)
    current = g.gpu()
    g.require(not baseline or baseline["uuid"] == current["uuid"], "changed device")
    print("driver_query_passed", file=sys.stderr, flush=True)


if __name__ == "__main__":
    if not set(sys.argv[1:]) & {"-h", "--help"}:
        g.require(g.os.geteuid() != 0, "requires unprivileged account")
        probe()
    g.main()
