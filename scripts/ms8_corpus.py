"""Prepare NVIDIA OpenCodeInstruct derivatives. CC BY 4.0, see docs/implementation/ms8-corpus.md.

No candidate execution except in a new WASI guest via ms8_wasi.grade.
"""

import argparse
import ast
import collections
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

SOURCE = "nvidia/OpenCodeInstruct"
REV = "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
SHARDS = {
    0: "342757e0c6b706c8f68cf0a867ead5c417d0273726453dbcfc934f5c3c6ca891",
    10: "c887eb84ebc90ff8b16db7f896d5b3386e4f315fea1ee7c97feece19da288ac7",
    20: "c00b39b733ea7ae0141b7402b5e4c78645ceb72fe5479a5e669df20e0d74f992",
    30: "1905b83021f20f14acd93a294a363c79e2e8ba67fd619401cafebfb30c03019d",
    40: "e8b0d00ad0f20494c9d390face2e5dad7e34412479e501ef770ceb0a4e3c07e4",
    45: "cd4f543fcfeb59bfa9e8c8e36c56923741c995ad14f0995c4f70e9e8c3fc2e01",
}
SAFE = {
    "math",
    "collections",
    "itertools",
    "functools",
    "bisect",
    "heapq",
    "re",
    "string",
    "typing",
    "statistics",
    "decimal",
    "fractions",
    "operator",
    "datetime",
    "calendar",
    "copy",
    "random",
    "json",
    "dataclasses",
    "enum",
    "array",
    "unicodedata",
}
FORBIDDEN = {
    "exec",
    "eval",
    "compile",
    "input",
    "exit",
    "quit",
    "open",
    "breakpoint",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "help",
    "print",
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def key(x):
    return digest(x.encode())


def norm(x):
    return " ".join(re.findall("[a-z0-9]+", x.lower()))


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    )


def signature(tree):
    # Ignore local names and documentation; retain control flow, attributes and literals.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.name = "f"
            node.returns = None
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
        if isinstance(node, ast.arg):
            node.arg = "v"
            node.annotation = None
        if isinstance(node, ast.Name) and node.id not in (
            "len",
            "max",
            "min",
            "sum",
            "range",
            "sorted",
            "int",
            "str",
            "set",
            "list",
            "abs",
            "all",
            "any",
            "zip",
            "enumerate",
        ):
            node.id = "v"
    return key(ast.dump(tree))


def safe(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(
            a.name.split(".")[0] not in SAFE for a in n.names
        ):
            return False
        if isinstance(n, ast.ImportFrom) and (n.level or n.module not in SAFE):
            return False
        if isinstance(n, ast.Name) and (n.id in FORBIDDEN or n.id.startswith("__")):
            return False
        if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            return False
    return True


def extract(row):
    if row["average_test_score"] != 1:
        return None
    q = row["input"].strip()
    out = row["output"].strip()
    if (
        not 70 <= len(q) <= 3000
        or not 70 <= len(out) <= 2800
        or len(row["unit_tests"]) > 9000
        or "<|" in q + out
    ):
        return None
    blocks = re.findall(
        r"```(?:python|py)\s*\n(.*?)```", out, re.DOTALL | re.IGNORECASE
    )
    if len(blocks) != 1:
        return None
    code = blocks[0].strip()
    tree = ast.parse(code)
    if not safe(tree) or not all(
        isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for n in tree.body
    ):
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0].decorator_list:
        return None
    name = funcs[0].name
    statuses = json.loads(row["tests_execution_status"])
    tests = json.loads(row["unit_tests"])
    if (
        not isinstance(tests, list)
        or not 5 <= len(tests) <= 30
        or statuses != ["pass"] * len(tests)
    ):
        return None
    unique = {}
    for test in tests:
        stmt = ast.parse(test.strip())
        if (
            len(stmt.body) != 1
            or not isinstance(stmt.body[0], ast.Assert)
            or not safe(stmt)
        ):
            return None
        calls = [
            n
            for n in ast.walk(stmt.body[0].test)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == name
        ]
        if len(calls) != 1:
            return None
        unique[ast.dump(calls[0])] = test.strip()
    if len(unique) < 5:
        return None
    if not re.fullmatch("[a-f0-9]{32}", row["id"]):
        return None
    return {
        "id": row["id"],
        "instruction": q,
        "entry": name,
        "solution": code,
        "checks": list(unique.values()),
        "domain": row["domain"],
        "origin": row["generation_algorithm"],
        "structure": signature(tree),
    }


def blocked():
    from . import (
        ms8_cases,
        ms8_dosecases,
        ms8_fresh,
        ms8_holdout_a,
        ms8_holdout_b,
        ms8_humaneval,
        ms8_small_repairs,
        ms8_traincases,
    )

    names = set()
    questions = []
    structures = set()
    for x in ms8_humaneval.items():
        names.add(norm(x["entry_point"]))
        tree = ast.parse(x["prompt"] + x["canonical_solution"])
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        for fn in funcs:
            questions.append(ast.get_docstring(fn) or x["prompt"])
            structures.add(signature(ast.Module(body=[fn], type_ignores=[])))
    for x in ms8_small_repairs.cases():
        questions.append(x.spec)
        names.add(norm(x.entry))
        structures.add(signature(ast.parse(x.solution)))
    for m in (
        ms8_holdout_a,
        ms8_holdout_b,
        ms8_dosecases,
        ms8_traincases,
        ms8_cases,
        ms8_fresh,
    ):
        for c in m.cases():
            questions.extend([c.plain, c.negative])
            for src in c.solution.values():
                for n in ast.parse(src).body:
                    if isinstance(n, ast.FunctionDef):
                        names.add(norm(n.name))
                        structures.add(signature(ast.Module(body=[n], type_ignores=[])))
    return names, structures, questions


def shingles(x, n):
    words = norm(x).split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def rows(root):
    import pyarrow.parquet as pq

    for i, h in SHARDS.items():
        p = root / f"{i:02}.parquet"
        if not p.exists():
            with urlopen(
                f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/data/train-{i:05}-of-00050.parquet",
                timeout=120,
            ) as response:
                data = response.read()
            if digest(data) != h:
                raise ValueError("download digest")
            p.write_bytes(data)
        if digest(p.read_bytes()) != h:
            raise ValueError("shard digest")
        for batch in pq.ParquetFile(p).iter_batches(2048):
            for row in batch.to_pylist():
                yield i, row


def prepare(root):
    names, structures, questions = blocked()
    banned = set().union(*(shingles(q, 10) for q in questions))
    prompts = {key(norm(q)) for q in questions}
    seen = set()
    freq = collections.Counter()
    stats = collections.Counter()
    pool = []
    for shard, row in rows(root):
        stats["raw"] += 1
        try:
            item = extract(row)
        except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError):
            continue
        if not item:
            continue
        stats["eligible"] += 1
        name = norm(item["entry"])
        q = item["instruction"]
        prompt = key(norm(q))
        family = key(" ".join(norm(q).split()[:32]))
        if name in names or banned.intersection(shingles(q, 10)):
            continue
        if (
            item["structure"] in structures
            or prompt in prompts
            or family in seen
            or item["id"] in seen
            or freq[name] >= 3
        ):
            continue
        seen.update([family, item["id"]])
        structures.add(item["structure"])
        prompts.add(prompt)
        freq[name] += 1
        item["shard"] = shard
        pool.append(item)
        if len(pool) % 2000 == 0:
            print(stats["raw"], len(pool), flush=True)
    pool.sort(key=lambda x: key("42:" + x["id"]))
    with (root / "pool.jsonl").open("x") as f:
        for x in pool:
            f.write(encode(x))
    print(dict(stats), len(pool), len(freq), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    prepare(args.directory)
