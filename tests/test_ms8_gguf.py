"""CPU-only synthetic fixtures. No device queries, external processes or network."""

import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import ms8_gguf as g

try:
    import pytest
except ImportError:  # Also runnable via stdlib unittest on a bare CPU host.
    pass
else:
    pytestmark = pytest.mark.unit


T4 = "0, GPU-12345678-1234-1234-1234-123456789abc, Tesla T4, 7.5, 580.65.06, 15360, 15000"


def storage_log():
    lines = [
        "print_info: arch = qwen3moe",
        "print_info: n_layer = 48",
        "print_info: n_embd = 2048",
        "print_info: n_expert = 128",
        "print_info: n_expert_used = 8",
        "llama_context: n_seq_max = 1",
        "llama_context: n_ctx = 2048",
        "llama_context: n_batch = 128",
        "llama_context: n_ubatch = 64",
        "llama_context: flash_attn = enabled",
    ]
    lines += [
        f"load_tensors: layer {i:3} assigned to device CUDA0, is_swa = 0"
        for i in range(49)
    ]
    lines += [
        f"tensor {name} (13 MiB iq3_xxs) buffer type overridden to CUDA0"
        for name in sorted(g.WEIGHTS)
    ]
    lines += [
        "load_tensors: offloaded 49/49 layers to GPU",
        "load_tensors:        CUDA0 model buffer size = 11298.23 MiB",
        "llama_context: CUDA_Host output buffer size = 0.60 MiB",
    ]
    lines += [f"llama_kv_cache: layer {i:3}: dev = CUDA0" for i in range(48)]
    lines += [
        "llama_kv_cache:      CUDA0 KV buffer size =   192.00 MiB",
        (
            "llama_kv_cache: size =  192.00 MiB (  2048 cells,  48 layers,  1/1 seqs), "
            "K (f16):   96.00 MiB, V (f16):   96.00 MiB"
        ),
        "sched_reserve: CUDA_Host compute buffer size = 0.80 MiB",
    ]
    return "\n".join(lines) + "\n"


def graph(tokens=1):
    ops = [("GET_ROWS", "token_embd.weight")]
    for layer in range(48):
        ops.extend(("SET_ROWS", f"cache_{kind}_l{layer}") for kind in "kv")
        ops.append(("FLASH_ATTN", "Qcur"))
        ops.extend(
            ("MUL_MAT_ID", f"blk.{layer}.ffn_{part}_exps.weight")
            for part in ("gate", "up", "down")
        )
    ops.append(("MUL_MAT", "output.weight"))
    return "## SPLIT #0: CUDA0 # 1 inputs: [inp_tokens (   0K)]\n" + "".join(
        f"node #{i:3} ({op:>10}):        result_output ({8 * tokens:4}K) [CUDA0         ] use=1,c=1:"
        f" {src:>20.20} ( 151M) [CUDA0         ]\n"
        for i, (op, src) in enumerate(ops)
    )


class Placement(unittest.TestCase):
    def test_exact_inventory(self):
        log = storage_log()
        self.assertEqual(g.placement(log)["cuda_weights"], 579)
        self.assertEqual(sum("_exps.weight" in name for name in g.WEIGHTS), 144)
        for name in (
            "token_embd",
            "output",
            "output_norm",
            "blk.47.ffn_up_exps",
            "blk.14.ffn_down_exps",
            "blk.0.ffn_gate_exps",
            "blk.12.ffn_gate_inp",
            "blk.47.attn_q_norm",
        ):
            line = next(
                line for line in log.splitlines() if line.startswith(f"tensor {name}.")
            )
            for bad in ("", line + "\n" + line, line.replace("CUDA0", "CPU_Mapped")):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    g.placement(log.replace(line, bad))

    def test_negative_and_ambiguous_storage(self):
        log = storage_log()
        for before, after in [
            ("49/49", "48/49"),
            ("CUDA0 model", "CUDA_Host model"),
            ("CUDA0 KV", "CPU KV"),
            ("dev = CUDA0", "dev = CPU"),
            ("layer  47:", "layer  46:"),
            ("V (f16)", "V (q8_0)"),
            ("192.00", "0.00"),
            ("n_expert = 128", "n_expert = 8"),
            ("assigned to device CUDA0", "assigned to device CUDA1"),
            ("enabled", "disabled"),
            ("n_ctx = 2048", "n_ctx = 4096"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                g.placement(log.replace(before, after, 1))
        for extra in (
            "CPU_Mapped model buffer size = 0.20 MiB",
            "CUDA_Host KV buffer size = 1 MiB",
            "falling back to CPU",
            "CUDA error",
            "llama_context: flash_attn = disabled",
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                g.placement(log + extra)
        with self.assertRaises(ValueError):
            g.placement("load_tensors: offloaded 49/49 layers to GPU")

    def test_require_request_evidence(self):
        trace = graph(12) + graph()
        self.assertEqual(g.scheduler(trace, trace)["request_nodes"], 580)
        for bad in (
            "",
            graph(),
            graph(12) * 2,
            graph() * 2,
            trace.replace("blk.47.ffn_down", "blk.46.ffn_down", 1),
            trace.replace("cache_v_l47", "cache_k_l47", 1),
            trace.replace("output.weight", "other.weight", 1),
            trace.replace("token_embd.weight", "other.weight", 1),
            trace.replace("( 151M) [CUDA0", "( 151M) [  CPU", 1),
            trace.replace("CUDA0 #", "CPU #", 1),
            trace.replace("[CUDA0 ", "[  CPU ", 1),
            trace.replace("FLASH_ATTN", "SOFT_MAX"),
            trace.replace("inp_tokens", "blk.2.ffn_up_exps.weight"),
            trace + "node #2 (X):",
        ):
            with self.assertRaises(ValueError):
                g.scheduler(trace + bad, bad)


class Safety(unittest.TestCase):
    def test_cli_refuses_before_assets(self):
        self.assertEqual(g.parse_gpu(T4)["free_mib"], 15000)
        for bad in (
            "",
            T4 + "\n" + T4,
            T4.replace("Tesla T4", "Tesla T40"),
            T4.replace("7.5", "8.0"),
            T4.replace("580.", "550."),
            T4.replace("15000", "12345"),
            T4.replace("Tesla T4", "A100"),
        ):
            with (
                patch.object(g.platform, "system", return_value="Linux"),
                patch.object(g.platform, "machine", return_value="x86_64"),
                patch.object(g.os, "geteuid", return_value=1000),
                patch.object(g.subprocess, "check_output", return_value=bad),
                patch.object(g, "download") as fetch,
                patch.object(g.Path, "mkdir") as mkdir,
            ):
                with self.assertRaises(ValueError):
                    g.main(["--run", "not-created"])
                fetch.assert_not_called()
                mkdir.assert_not_called()

    def test_fixed_runtime(self):
        opts = g.options(8080)
        for flag, value in {
            "--host": "127.0.0.1",
            "--device": "CUDA0",
            "--split-mode": "none",
            "--gpu-layers": "all",
            "--fit": "off",
            "--lazy-mode": "off",
            "--load-mode": "none",
            "--parallel": "1",
            "--ctx-size": "2048",
            "--batch-size": "128",
            "--ubatch-size": "64",
            "--flash-attn": "on",
            "--cache-type-k": "f16",
            "--cache-type-v": "f16",
            "--cache-ram": "0",
            "--moe-cache-mib": "0",
        }.items():
            self.assertEqual(opts[opts.index(flag) + 1], value)
        self.assertTrue(
            {
                "--offline",
                "--no-webui",
                "--no-warmup",
                "--no-context-shift",
                "--kv-offload",
                "--op-offload",
            }
            <= set(opts)
        )
        self.assertFalse({"--cpu-moe", "--n-cpu-moe", "--no-kv-offload"} & set(opts))
        version = "version: 1 (build 13712, commit 0376b39f9)"
        help_text = " ".join(opts)
        devices = "Available devices:\n  CUDA0: Tesla T4 (15360 MiB, 15000 MiB free)\n"
        g.check_runtime(version, help_text, devices)
        for args in [
            (version.replace("0376", "dead"), help_text, devices),
            (version, help_text.replace("--fit", "--fit-target"), devices),
            (version, help_text, devices * 2),
            (version, help_text, devices.replace("T4", "A100")),
        ]:
            with self.assertRaises(ValueError):
                g.check_runtime(*args)
        for port in (0, -1, 65536, "8080", True):
            with self.assertRaises(ValueError):
                g.options(port)

    def test_verified_only(self):
        asset = g.Asset(
            "https://example.invalid/test", 3, hashlib.sha256(b"abc").hexdigest()
        )
        with self.assertRaises(ValueError):
            g.download(asset, None)
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "test"
            for data in (b"ab", b"abcd", b"bad"):
                with self.assertRaises(ValueError):
                    g.verified_copy(io.BytesIO(data), target, asset)
                self.assertEqual(list(Path(root).iterdir()), [])
            g.verified_copy(io.BytesIO(b"abc"), target, asset)
            self.assertEqual(target.read_bytes(), b"abc")
        for dest in (
            "http://github.com/x",
            "https://github.com.evil.invalid/",
            "https://localhost/",
        ):
            with self.assertRaises(ValueError):
                g.Redirects().redirect_request(None, None, 302, "", {}, dest)

    def test_flat_archives(self):
        def archive(root, name, kind=tarfile.REGTYPE, link=""):
            path = root / "archive"
            with tarfile.open(path, "w:gz") as tar:
                tar.addfile(tarfile.TarInfo("root/libx.so.1"))
                entry = tarfile.TarInfo(name)
                entry.type, entry.linkname = kind, link
                tar.addfile(entry)
            return [(path, "root")]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            g.unpack(
                archive(root, "root/libx.so", tarfile.SYMTYPE, "libx.so.1"), root / "ok"
            )
            self.assertFalse((root / "ok/libx.so").is_symlink())
            self.assertTrue((root / "ok/libx.so").samefile(root / "ok/libx.so.1"))
            for i, args in enumerate(
                [
                    ("root/../x",),
                    ("/absolute",),
                    ("root/libx.so.1",),
                    ("root/x", tarfile.FIFOTYPE),
                    ("root/x", tarfile.LNKTYPE, "y"),
                    ("root/libx.so", tarfile.SYMTYPE, "../libx.so.1"),
                    ("root/libx.so", tarfile.SYMTYPE, "libx.so"),
                ]
            ):
                with self.assertRaises(ValueError):
                    g.unpack(archive(root, *args), root / str(i))


class Generation(unittest.TestCase):
    def test_prompt_and_smoke(self):
        text = "ñ\n  x"
        rendered = "<|im_start|>user\nñ\n  x<|im_end|>\n<|im_start|>assistant\n"
        ids = [151644, 882, 198, 123, 198, 987, 151645, 198, 151644, 77091, 198]

        def make(prompt=rendered, tokens=ids):
            call = Mock(
                side_effect=[
                    {"chat_template": "fixture"},
                    {"prompt": prompt},
                    {"tokens": [151643]},
                    {"tokens": tokens},
                ]
            )
            with patch.object(g, "TEMPLATE", hashlib.sha256(b"fixture").hexdigest()):
                return g.fixed_prompt(call, text, 16)

        payload = make()
        self.assertEqual(payload["prompt"], ids)
        self.assertEqual(
            (payload["temperature"], payload["seed"], payload["n_predict"]), (0, 42, 16)
        )
        for bad in (
            [1] + ids,
            ids[:-1],
            ids[:3] + [151645] + ids[3:],
            ids[:3] + [1] * 1790 + ids[3:],
        ):
            with self.assertRaises(ValueError):
                make(tokens=bad)
        with self.assertRaises(ValueError):
            make(prompt=rendered.strip())
        with self.assertRaises(ValueError):
            g.fixed_prompt(None, "test", 257)
        result = {
            "content": "synthetic output",
            "tokens": [1, 2, 151645],
            "tokens_predicted": 3,
            "stop": True,
            "truncated": False,
            "stop_type": "eos",
            "generation_settings": payload,
            "tokens_evaluated": len(ids),
            "timings": {
                "prompt_n": len(ids),
                "predicted_n": 3,
                "cache_n": 0,
                "prompt_ms": 1,
                "predicted_ms": 2,
            },
        }
        g.validate_completion(payload, result)
        for bad in (
            {"truncated": True},
            {"tokens": [1, 2, 3]},
            {"stop_type": "limit"},
            {"content": ""},
            {"generation_settings": dict(payload, seed=7)},
            {"timings": dict(result["timings"], predicted_ms=float("nan"))},
        ):
            with self.assertRaises(ValueError):
                g.validate_completion(payload, {**result, **bad})
