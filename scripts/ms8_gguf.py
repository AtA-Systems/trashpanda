"""MS8 single-T4 placement probe, not a coding benchmark.

Standard library only. After separate authorization: --run NEW_PRIVATE_DIRECTORY
on an isolated, unprivileged Linux host. Retains report.json and server.log
(including prompt/output); verified downloads and runtime are ephemeral. Never
executes completions. Even complete loader + scheduler evidence cannot certify
physical residency, transfer behavior or bitwise repeatability.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit


class Asset(NamedTuple):
    url: str
    size: int
    sha256: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]


COMMIT = "0376b39f91ade6d482b3a863771cb18114c6fa9e"
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13712/"
BIN = "llama-b13712-bin-ubuntu-cuda-12.8-x64.tar.gz"
RUNTIME = (
    Asset(
        RELEASE + BIN,
        244412701,
        "4def28d6cc87846414c502ff105a03d93e961e9f8079830963d03a3331cafeb2",
    ),
    Asset(
        RELEASE + "cudart-" + BIN,
        594379776,
        "0053e9a6df6bca6922854aede7ac79cf4783828a6c3188dd7afef788ca34fcda",
    ),
)
MODEL = Asset(
    "https://huggingface.co/mradermacher/Qwen3-Coder-30B-A3B-Instruct-i1-GGUF/"
    "resolve/4234cd8b2fbbf28c29249f2174b5f3edf19e90e8/"
    "Qwen3-Coder-30B-A3B-Instruct.i1-IQ3_XXS.gguf",
    11849329696,
    "291ccf9b610e6b74348459b49f27ccc8037a3ffc49530ce52a5cbbcdb0993ecc",
)
# Qwen tokenizer_config.json @ b2cff646eb4bb1d68355c01b18ae02e7cf42d120
# /props returns lexer_result.source: common/jinja/lexer.cpp strips one final LF.
TEMPLATE = "32bf2564d2245b98298677d3ac2332ab50bc3279740c13c3974689464b38aa3c"
HOST = "127.0.0.1"
SMOKE = "Write the numbers one through five in English, separated by spaces."
BASE_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        host = dest.hostname or ""
        regional = bool(
            req is not None
            and req.full_url == MODEL.url
            and re.fullmatch(r"(?:[a-z0-9][a-z0-9-]{0,62}\.){1,3}cdn\.hf\.co", host)
        )
        if re.fullmatch(r"[a-z0-9.-]{1,253}", host):
            print("redirect host:", host, file=sys.stderr, flush=True)
        require(
            dest.scheme == "https"
            and dest.port in (443, None)
            and dest.username is None
            and (
                regional
                or dest.hostname
                in {
                    "github.com",
                    "release-assets.githubusercontent.com",
                    "huggingface.co",
                    "cas-bridge.xethub.hf.co",
                    "us.aws.cdn.hf.co",
                    "cdn-lfs.huggingface.co",
                }
            ),
            "unexpected asset redirect",
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(asset, root):
    require(asset in (*RUNTIME, MODEL), "unpinned asset")
    target = root / asset.name
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), Redirects())
    with client.open(asset.url, timeout=120) as response:
        require(response.status == 200, "asset HTTP status")
        return verified_copy(response, target, asset)


def verified_copy(source, target, asset):
    digest = hashlib.sha256()
    count = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        partial = Path(out.name)
        try:
            while chunk := source.read(1024 * 1024):
                count += len(chunk)
                require(count <= asset.size, "oversized asset")
                digest.update(chunk)
                out.write(chunk)
            require(
                count == asset.size and digest.hexdigest() == asset.sha256,
                "asset length or SHA-256 mismatch: " + asset.name,
            )
            out.close()
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return target


def unpack(archives, dest):
    """b13712 release.yml: flat, single-root archives. Never extract a link.

    Resolve only intra-archive versioned .so aliases to verified regular files.
    All writes are inside a fresh private tree, discarded on any error.
    """
    dest.mkdir(mode=0o700)
    budget = 4 * 1024**3
    seen = set()
    for archive, prefix in archives:
        aliases, files = {}, set()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if member.isdir() and member.name == prefix:
                    continue
                root, _, name = member.name.partition("/")
                require(
                    root == prefix
                    and re.fullmatch(r"[A-Za-z0-9_+][\w.+-]*", name)
                    and name not in seen
                    and len(seen) < 1024,
                    "unsafe archive path",
                )
                seen.add(name)
                if member.issym():
                    require(
                        all(
                            re.fullmatch(r"lib[\w+-]+\.so(?:\.\d+)*", s)
                            for s in (name, member.linkname)
                        ),
                        "unsafe library alias",
                    )
                    aliases[name] = member.linkname
                    continue
                budget -= member.size
                require(
                    member.isreg() and member.size >= 0 and budget >= 0,
                    "unsafe archive member",
                )
                files.add(name)
                with tar.extractfile(member) as src, (dest / name).open("xb") as out:
                    shutil.copyfileobj(src, out)
                (dest / name).chmod(0o700 if name == "llama-server" else 0o600)
        while aliases:
            ready = [name for name, link in aliases.items() if link in files]
            require(ready, "cyclic or missing library alias")
            for name in ready:
                os.link(dest / aliases.pop(name), dest / name)
                files.add(name)


def parse_gpu(csv):
    rows = csv.strip().splitlines()
    require(len(rows) == 1, "exactly one physical T4 required")
    index, uuid, name, cc, driver, total, free = map(str.strip, rows[0].split(","))
    require(
        index == "0"
        and re.fullmatch(
            r"GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", uuid, re.IGNORECASE
        )
        and name in ("Tesla T4", "NVIDIA T4", "NVIDIA Tesla T4")
        and cc == "7.5"
        and re.fullmatch(r"\d+(?:\.\d+)+", driver)
        and int(driver.split(".")[0]) >= 580
        and 0 <= int(free) <= int(total) <= 16384
        and int(total) >= 14500,
        "expected T4 CC 7.5 and CUDA-13-capable driver",
    )
    return {
        "uuid": uuid,
        "name": name,
        "driver": driver,
        "cc": cc,
        "total_mib": int(total),
        "free_mib": int(free),
    }


def gpu():
    # Do not inherit a visibility mask (or LD_PRELOAD / LLAMA_ARG_* / managed memory).
    return parse_gpu(
        subprocess.check_output(
            [
                "/usr/bin/nvidia-smi",
                "--query-gpu=index,uuid,name,compute_cap,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            env=BASE_ENV,
            timeout=10,
        )
    )


def options(port):
    require(type(port) is int and 1024 <= port <= 65535, "invalid local port")
    # Force positive per-tensor diagnostics, not just a layer count. The loader
    # emits "buffer type overridden to" for each actual match (not optional probes).
    return [
        "--model",
        MODEL.name,
        "--offline",
        "--host",
        HOST,
        "--port",
        str(port),
        "--api-key-file",
        "key",
        "--no-webui",
        "--no-webui-mcp-proxy",
        "--no-slots",
        "--device",
        "CUDA0",
        "--split-mode",
        "none",
        "--fit",
        "off",
        "--gpu-layers",
        "all",
        "--override-tensor",
        r"^token_embd\.weight$=CUDA0,.*=CUDA0",
        "--kv-offload",
        "--op-offload",
        "--moe-cache-mib",
        "0",
        "--load-mode",
        "none",
        "--lazy-mode",
        "off",
        "--cache-ram",
        "0",
        "--parallel",
        "1",
        "--ctx-size",
        "2048",
        "--batch-size",
        "128",
        "--ubatch-size",
        "64",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--no-context-shift",
        "--no-warmup",
        "--no-cache-prompt",
        "--jinja",
        "--verbose",
        "--no-log-prefix",
        "--log-colors",
        "off",
    ]


def check_runtime(version, help_text, devices):
    match = re.search(r"\bbuild 13712, commit ([0-9a-f]{7,40})\)", version)
    require(match and COMMIT.startswith(match[1]), "wrong llama.cpp build")
    available = set(re.findall(r"--[\w-]+", help_text))
    missing = {arg for arg in options(8080) if arg.startswith("--")} - available
    require(not missing, f"unsupported flags: {sorted(missing)}")
    listing = devices.partition("Available devices:\n")[2].strip()
    match = re.fullmatch(
        r"CUDA0: (?:NVIDIA )?(?:Tesla )?T4 \((\d+) MiB, (\d+) MiB free\)", listing
    )
    require(
        match and 13500 <= int(match[2]) <= int(match[1]) <= 16384,
        "expected only CUDA0 T4 with adequate free memory",
    )


def nonempty_paths(runtime, drivers):
    return str(runtime) if not drivers else f"{runtime}:{drivers}"


def prepare(root, device, report):
    archives = [download(asset, root) for asset in RUNTIME]
    bin_dir = root / "bin"
    unpack(
        zip(archives, ("llama-b13712", RUNTIME[1].name.removesuffix(".tar.gz"))),
        bin_dir,
    )
    server = str(bin_dir / "llama-server")
    env = dict(
        BASE_ENV,
        HOME=str(root),
        LD_LIBRARY_PATH=nonempty_paths(bin_dir, BASE_ENV.get("LD_LIBRARY_PATH")),
        CUDA_VISIBLE_DEVICES=device["uuid"],
        GGML_SCHED_DEBUG="2",
    )
    report["environment"] = env

    def inspect(*args):
        return subprocess.check_output(
            args, cwd=root, env=env, stderr=subprocess.STDOUT, timeout=90, text=True
        )

    deps = report["ldd"] = [
        inspect("/usr/bin/ldd", path)
        for path in (server, str(bin_dir / "libggml-cuda.so"))
    ]
    require(all("not found" not in dep for dep in deps), "missing runtime dependency")
    for lib in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
        require(f"{lib} => {bin_dir / lib} (" in deps[1], f"missing bundled {lib}")
    for name, path in re.findall(
        r"(lib(?:ggml|llama|cublas|cudart|mtmd)\S*) => (\S+)", "\n".join(deps)
    ):
        require(Path(path) == bin_dir / name, "shadowed native library")
    version = report["version"] = inspect(server, "--version")
    help_text = inspect(server, "--help")
    devices = report["devices"] = inspect(server, "--list-devices")
    check_runtime(version, help_text, devices)
    download(MODEL, root)
    return server, env


BLOCK = [
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_k_norm",
    "attn_q_norm",
    "ffn_norm",
    "ffn_gate_inp",
    "ffn_gate_exps",
    "ffn_down_exps",
    "ffn_up_exps",
]
WEIGHTS = {"token_embd.weight", "output_norm.weight", "output.weight"} | {
    f"blk.{i}.{name}.weight" for i in range(48) for name in BLOCK
}


def placement(log):
    """Require an exact b13712 storage inventory. Host compute/I/O buffers aren't weights."""
    fields = {
        "arch": "qwen3moe",
        "n_embd": "2048",
        "n_layer": "48",
        "n_expert": "128",
        "n_expert_used": "8",
        "n_ctx": "2048",
        "n_seq_max": "1",
        "n_batch": "128",
        "n_ubatch": "64",
        "flash_attn": "enabled",
    }
    for key, value in fields.items():
        values = re.findall(
            rf"^(?:print_info|llama_context): +{key} += *(.+)$", log, re.MULTILINE
        )
        require(values == [value], f"undefined or conflicting {key}: {values}")
    overrides = re.findall(
        r"^tensor (\S+) \(\d+ MiB \S+\) buffer type overridden to CUDA0$",
        log,
        re.MULTILINE,
    )
    require(
        len(overrides) == log.count("buffer type overridden") == len(WEIGHTS)
        and set(overrides) == WEIGHTS,
        "missing, duplicate or non-CUDA tensor override",
    )
    layers = re.findall(
        r"^load_tensors: layer +(\d+) assigned to device CUDA0, is_swa = 0$",
        log,
        re.MULTILINE,
    )
    kv = re.findall(r"^llama_kv_cache: layer +(\d+): dev = CUDA0$", log, re.MULTILINE)
    require(
        list(map(int, layers)) == list(range(49))
        and log.count("assigned to device") == 49
        and re.findall(r"^load_tensors: offloaded (.*)$", log, re.MULTILINE)
        == ["49/49 layers to GPU"],
        "incomplete layer placement",
    )
    require(
        list(map(int, kv)) == list(range(48)) and log.count(": dev = ") == 48,
        "incomplete KV layer placement",
    )
    buffers = [
        line
        for line in log.splitlines()
        if re.search(r"\b(model|KV) buffer size", line, re.IGNORECASE)
    ]
    require(len(buffers) == 2, "unexpected model/KV buffers")
    model = re.fullmatch(
        r"load_tensors: +CUDA0 model buffer size = +(\d+\.\d+) MiB", buffers[0]
    )
    require(
        model
        and 11000 < float(model[1]) < 12000
        and re.fullmatch(
            r"llama_kv_cache: +CUDA0 KV buffer size = +192\.00 MiB", buffers[1]
        ),
        "wrong storage buffers",
    )
    require(
        re.search(
            r"^llama_kv_cache: size = +192\.00 MiB \( *2048 cells, +48 layers, +1/1 seqs\), "
            r"K \(f16\): +96\.00 MiB, V \(f16\): +96\.00 MiB$",
            log,
            re.MULTILINE,
        )
        and log.count("llama_kv_cache: size =") == 1,
        "wrong KV format",
    )
    require(
        not re.search(
            r"out of memory|failed to allocate|fall(?:ing)?[ -]?back to (?:the )?(?:CPU|host)|"
            r"CPU fallback|using (?:CPU|CUDA_Host)\S* instead|unused tensor|lazy read enabled|"
            r"partial load|CUDA error|unified memory enabled|copying KV buffer|"
            r"(?:CPU\w*|CUDA_Host) +(?:weight|model|KV) buffers?\b|"
            r"(?:\.weight|_exps)\b[^\n]*\b(?:on|to|using) (?:CPU|CUDA_Host)",
            log,
            re.IGNORECASE,
        ),
        "fallback or allocation failure",
    )
    return {
        "cuda_weights": len(overrides),
        "packed_expert_tensors": 144,
        "model_mib": float(model[1]),
        "kv_mib": 192,
    }


def assignments(chunk):
    # ggml-backend.cpp prints ops truncated to ten characters, devices to five.
    splits = re.findall(r"## SPLIT #\d+: (\S+) # \d+ inputs", chunk)
    nodes = re.findall(
        r"node # *\d+ \( *(\S+?)\): [^\n\[]+\[ *(\S+) +[^\]]*\] use=\d+,c=[01]:", chunk
    )
    require(
        len(splits) == chunk.count("## SPLIT")
        and set(splits) == {"CUDA0"}
        and len(nodes) == chunk.count("node #")
        and {dev for _, dev in nodes} == {"CUDA0"},
        "missing, ambiguous or non-CUDA scheduler assignment",
    )
    require(
        not re.search(
            r"## SPLIT [^\n]*(?:\.weight|blk\.\d+\.|cache_[kv])|"
            r"(?:\.weight|blk\.\d+\.|cache_[kv])[^\[\n]*\[ *(?!CUDA0 )\S+",
            chunk,
        ),
        "possible weight or KV transfer",
    )
    return len(splits), len(nodes)


def scheduler(log, request_log):
    # Require request-time assignments, not just startup graph reservations.
    assignments(log)
    splits, nodes = assignments(request_log)
    # GET_ROWS returns n_tokens x 2048 f32. fmt_size reports integer KiB.
    # Distinguish actual prefill/decode shapes; two reservations aren't enough.
    expected = {name[:20] for name in WEIGHTS if "_exps." in name}
    expected_kv = {f"cache_{kind}_l{i}" for kind in "kv" for i in range(48)}
    shapes = []
    for graph in request_log.split("## SPLIT #0:")[1:]:
        lookup = re.findall(
            r"node # *\d+ \( *GET_ROWS\): [^\n]*?\( *(\d+)K\) "
            r"\[CUDA0 +[^\]]*\] use=\d+,c=1: +token_embd\.weight "
            r"\([^)]*\) \[CUDA0 ",
            graph,
        )
        experts = re.findall(
            r"node # *\d+ \(MUL_MAT_ID\): [^\n]*?use=\d+,c=1: +"
            r"(blk\.\d+\.ffn_\S+) \([^)]*\) \[CUDA0 ",
            graph,
        )
        # Single stream: cpy_k/v emit SET_ROWS with the named cache as src[2].
        writes = re.findall(
            r"\( *SET_ROWS\): [^\n]*?use=\d+,c=1:[^\n]*? "
            r"(cache_[kv]_l\d+) \([^)]*\) \[CUDA0 ",
            graph,
        )
        require(
            len(writes) == 96 and set(writes) == expected_kv,
            "incomplete CUDA KV writes",
        )
        require(
            re.search(
                r"\( *MUL_MAT\): +result_output [^\n]*?use=\d+,c=1: +output\.weight "
                r"\([^)]*\) \[CUDA0 ",
                graph,
            ),
            "missing CUDA output projection",
        )
        require(
            len(lookup) == 1
            and len(experts) == 144
            and set(experts) == expected
            and len(re.findall(r"\(FLASH_ATTN\): [^\n]*?use=\d+,c=1:", graph)) == 48,
            "incomplete attention/expert/lookup graph",
        )
        shapes.append(int(lookup[0]))
    require(
        len(shapes) >= 2 and shapes[0] > 8 and shapes[0] % 8 == 0 and shapes[-1] == 8,
        "missing prefill or single-token decode graph",
    )
    return {"request_splits": splits, "request_nodes": nodes, "embedding_kib": shapes}


def request(port, key, path, body=None):
    # No proxy, redirect handling, URL input, tools or shell.
    conn = http.client.HTTPConnection(
        HOST, port, timeout=180 if path == "/completion" else 10
    )
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status == 503 and path == "/health":
            return None
        require(response.status == 200, f"{path}: HTTP {response.status}")
        data = response.read(2**20 + 1)
        require(len(data) <= 2**20, "oversized response")
        return json.loads(data)
    finally:
        conn.close()


# EXP-037: exact reference tokens, not a general chat formatter.
DIRECT_IDS = (
    151644,
    872,
    198,
    7985,
    279,
    5109,
    825,
    1526,
    4236,
    304,
    6364,
    11,
    18663,
    553,
    12621,
    13,
    151645,
    198,
    151644,
    77091,
    198,
)


def fixed_prompt(call, text, cap, *, direct=False):
    """Prepare one plain user turn for /completion. No tool/template parameters."""
    require(
        type(cap) is int
        and 1 <= cap <= 256
        and isinstance(text, str)
        and text.strip()
        and "<|" not in text
        and len(text) <= 32768,
        "invalid fixed prompt",
    )
    if direct:
        require(text == SMOKE and cap == 16, "direct mode is smoke only")
        rendered = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    else:
        template = call("/props")["chat_template"]
        require(
            hashlib.sha256(template.encode()).hexdigest() == TEMPLATE,
            "unreviewed template",
        )
        rendered = call(
            "/apply-template", {"messages": [{"role": "user", "content": text}]}
        )["prompt"]
    require(
        rendered == f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
        "unexpected role framing",
    )

    def tokenize(content):
        return call(
            "/tokenize",
            {"content": content, "add_special": False, "parse_special": True},
        )["tokens"]

    require(tokenize("<|endoftext|>") == [151643], "wrong end-of-text ID")
    ids = tokenize(rendered)
    require(
        8 < len(ids) <= 1792
        and len(ids) + cap <= 2048
        and (tuple(ids) == DIRECT_IDS if direct else ids[:3] == [151644, 882, 198])
        and ids[-5:] == [151645, 198, 151644, 77091, 198]
        and all(type(i) is int and 0 <= i < 151643 for i in ids[3:-5]),
        "prompt budget or tokenizer mismatch",
    )
    return {
        "prompt": ids,
        "n_predict": cap,
        "seed": 42,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
        "stream": False,
        "return_tokens": True,
        "ignore_eos": False,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }


def validate_completion(payload, result):
    tokens, timings = result["tokens"], result["timings"]
    count, cap = len(tokens), payload["n_predict"]
    require(
        result["stop"] is True
        and result["truncated"] is False
        and result["content"].strip()
        and 2 <= count == result["tokens_predicted"] <= cap
        and all(type(i) is int and 0 <= i < 151643 for i in tokens[:-1])
        and type(tokens[-1]) is int
        and (0 <= tokens[-1] < 151643 or tokens[-1] in (151643, 151645))
        and (
            (result["stop_type"] == "limit" and count == cap)
            or (
                result["stop_type"] in ("eos", "word")
                and tokens[-1] in (151643, 151645)
            )
        ),
        "invalid completion or stop",
    )
    require(
        all(
            result["generation_settings"][k] == payload[k]
            for k in ("seed", "temperature", "n_predict")
        ),
        "sampling settings changed",
    )
    require(
        timings["prompt_n"] == result["tokens_evaluated"] == len(payload["prompt"])
        and timings["predicted_n"] == count
        and timings["cache_n"] == 0
        and all(
            math.isfinite(timings[k]) and timings[k] > 0
            for k in ("prompt_ms", "predicted_ms")
        ),
        "incomplete timing or cached prompt",
    )


def monitor(proc, device, samples, stop):
    try:
        while not stop.is_set():
            current = gpu()
            require(current["uuid"] == device["uuid"], "GPU changed")
            status = Path(f"/proc/{proc.pid}/status").read_text()
            rss = int(re.search(r"VmHWM:\s+(\d+) kB", status)[1])
            samples.append(
                (time.monotonic(), current["total_mib"] - current["free_mib"], rss)
            )
            stop.wait(0.15)
    finally:
        stop.set()


def pilot(root, output, device, report, *, direct=False):
    server, env = prepare(root, device, report)
    key = secrets.token_hex(32)
    (root / "key").write_text(key + "\n")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    argv = report["argv"] = [server, *options(port)]
    current = report["before_launch"] = gpu()
    require(
        current["uuid"] == device["uuid"] and current["free_mib"] >= 14000,
        "T4 unavailable",
    )
    log = output / "server.log"
    samples = []
    stop = threading.Event()
    start = time.monotonic()
    with log.open("xb") as out:
        proc = subprocess.Popen(
            argv,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    watcher = threading.Thread(
        target=monitor, args=(proc, device, samples, stop), daemon=True
    )

    def call(path, body=None):
        require(
            proc.poll() is None and not stop.is_set(), "server or GPU monitor stopped"
        )
        return request(port, key, path, body)

    try:
        watcher.start()
        while True:
            require(time.monotonic() - start < 600, "server readiness timeout")
            try:
                if call("/health") == {"status": "ok"}:
                    break
            except ConnectionRefusedError:
                pass
            time.sleep(0.4)
        report["startup_seconds"] = time.monotonic() - start
        startup = log.read_text(errors="replace")
        require(
            re.search(
                rf"listening on http://(?:localhost|127\.0\.0\.1):{port}$",
                startup,
                re.MULTILINE,
            ),
            "missing loopback listener",
        )
        report["storage"] = placement(startup)
        report["startup_splits_nodes"] = assignments(startup)
        report["user"] = SMOKE
        payload = report["request"] = fixed_prompt(call, SMOKE, 16, direct=direct)
        if direct:
            report["input_mode"] = "pinned_direct_tokens"
        else:
            report["template_sha256"] = TEMPLATE
        offset = report["request_log_offset"] = log.stat().st_size
        begin = time.monotonic()
        response = report["response"] = call("/completion", payload)
        end = time.monotonic()
        report["request_seconds"] = end - begin
        validate_completion(payload, response)
        require(proc.poll() is None and not stop.is_set(), "server or monitor exited")
    finally:
        stop.set()
        if watcher.ident is not None:
            watcher.join(12)
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        report["samples_seconds_gpu_used_mib_server_hwm_kib"] = [
            (t - start, used, rss) for t, used, rss in samples
        ]
    require(proc.returncode in (0, -15), "unclean server exit")
    require(
        any(begin <= t <= end for t, _, _ in samples), "no GPU sample during generation"
    )
    report["sampled_device_peak_mib"] = max(used for _, used, _ in samples)
    report["server_hwm_kib"] = max(rss for _, _, rss in samples)
    raw = log.read_bytes()
    report["log_sha256"] = hashlib.sha256(raw).hexdigest()
    full = raw.decode(errors="replace")
    placement(full)
    report["scheduler"] = scheduler(full, raw[offset:].decode(errors="replace"))
    report["status"] = "smoke_complete_residency_unverified"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, metavar="NEW_DIRECTORY")
    parser.add_argument("--direct-smoke", action="store_true")
    args = parser.parse_args(argv)
    require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and os.geteuid() != 0,
        "requires unprivileged Linux x86-64",
    )
    device = gpu()
    require(device["free_mib"] >= 14000, "insufficient free T4 memory")
    output = args.run.absolute()
    require(not re.search(r"[:$\s]", str(output)), "unsafe library path")
    require(shutil.disk_usage(output.parent).free >= 20 * 1024**3, "need 20 GiB free")
    available = int(
        re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())[1]
    )
    require(available >= 4 * 1024**2, "need at least 4 GiB available host RAM")
    output.mkdir(mode=0o700)
    report = {
        "status": "failed",
        "residency": "unverified: no profiler/copy trace",
        "device": device,
        "os": platform.platform(),
        "libc": platform.libc_ver(),
        "host_available_kib": available,
        "commit": COMMIT,
        "assets": [a._asdict() for a in (*RUNTIME, MODEL)],
    }
    try:
        with tempfile.TemporaryDirectory(dir=output) as root:
            pilot(Path(root), output, device, report, direct=args.direct_smoke)
    except Exception as exc:
        report["error"] = (
            str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        )
        raise
    finally:
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
