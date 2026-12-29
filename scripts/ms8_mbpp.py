"""Pinned sanitized MBPP, fetched on demand. Run `python -m scripts.ms8_mbpp`
with pyarrow, wasmtime==51.0.0 and the ms8_wasi setup archive to audit both
splits without model inference. No examples or solutions are persisted.

Use train for development, never test for selection. Exact matches cannot
exclude paraphrases, similar algorithms or pretraining contamination. HumanEval
IDs are unrelated; compare its docstrings rather than Python prompt scaffolding.
WASI verdicts inherit ms8_wasi's resource limits and shared guest namespace;
a runtime failure alone doesn't diagnose a missing dependency.
"""

import ast
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from urllib.request import urlopen

from scripts import ms8_humaneval, ms8_wasi

REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
_BASE = f"https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/{REVISION}/sanitized"
# Upstream LFS SHA-256 and full shard cardinality (not the separate prompt split).
_SHARDS = {
    "train": ("d95f8ad6d2fff08fe4826122d6e3e31f75716825d0c5c340d297aca5e9e0de0e", 120),
    "test": ("e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850", 257),
}


def items(split: str) -> list[dict]:
    """Verify bytes before decoding; preserve upstream order and all columns."""
    if split not in _SHARDS:
        raise ValueError("expected train or test")
    digest, count = _SHARDS[split]
    with urlopen(f"{_BASE}/{split}-00000-of-00001.parquet", timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"MBPP {split} SHA-256 mismatch")

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = pq.read_table(pa.BufferReader(data)).to_pylist()
    if len(rows) != count or len({r["task_id"] for r in rows}) != count:
        raise ValueError(f"incomplete or duplicate MBPP {split} records")
    return rows


def _entries(row: dict) -> list[ast.FunctionDef]:
    # Select the public interface, not untested helper definitions.
    tests = ast.parse("\n".join(row["test_list"]))
    names = {n.id for n in ast.walk(tests) if isinstance(n, ast.Name)}
    entries = [
        n
        for n in ast.parse(row["code"]).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if not entries:
        raise ValueError(f"no tested reference function for {row['task_id']}")
    return entries


def prompt(row: dict) -> str:
    signatures = "\n".join(
        f"def {n.name}({ast.unparse(n.args)}):" for n in _entries(row)
    )
    return (
        "Return complete Python code implementing the following interface, including "
        "any necessary imports. Return only Python code, without explanation.\n\n"
        f"{row['prompt']}\n\n{signatures}"
    )


def grade(source: str, row: dict) -> str:
    """One fresh guest per candidate. Execute every supplied test at module scope."""
    # Task 56 itself defines check. Install the HumanEval adapter only AFTER
    # the assertions, so they still see the candidate's original globals.
    tests = "\n".join([*row["test_imports"], *row["test_list"], "def check(_): pass"])
    return ms8_wasi.grade(source, tests, _entries(row)[0].name, ms8_wasi.ASSETS)


def _stem(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _human_stems(row: dict) -> set[str]:
    tree = ast.parse(row["prompt"])
    entry = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == row["entry_point"]
    )
    # HumanEval/115 places an import before its description.
    doc = next(
        (
            n.value.value
            for n in entry.body
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        ),
        None,
    )
    if not doc:
        raise ValueError(f"missing HumanEval stem: {row['task_id']}")
    # Also compare the lead paragraph without common example sections.
    lead = re.split(
        r"\n\s*\n|>>>|\b(?:for example|examples?)\s*[:,]", doc, flags=re.IGNORECASE
    )[0]
    return {_stem(doc), _stem(lead)} - {""}


def audit() -> None:
    splits = {s: items(s) for s in _SHARDS}
    train, test = splits["train"], splits["test"]
    print("shared IDs:", {r["task_id"] for r in train} & {r["task_id"] for r in test})
    stems = defaultdict(list)
    imports = set()
    for split, rows in splits.items():
        verdicts = Counter()
        for row in rows:
            stems[_stem(row["prompt"])].append((split, row["task_id"]))
            prompt(row)
            program = "\n".join([row["code"], *row["test_imports"], *row["test_list"]])
            imports.update(
                ast.unparse(n)
                for n in ast.walk(ast.parse(program))
                if isinstance(n, (ast.Import, ast.ImportFrom))
            )
            verdict = grade(row["code"], row)
            verdicts[verdict] += 1
            if verdict != "pass":
                print(split, row["task_id"], verdict, flush=True)
        print(split, dict(verdicts), flush=True)
    print("repeated MBPP stems:", [ids for ids in stems.values() if len(ids) > 1])
    # Probe static imports separately, even for paths not reached by assertions.
    for statement in sorted(imports):
        result = ms8_wasi.grade(
            statement, "def check(_): pass", "check", ms8_wasi.ASSETS
        )
        if result != "pass":
            print("unsupported import:", statement, result)
    print("static imports checked:", len(imports))
    human = ms8_humaneval.items()
    matches = [
        (r["task_id"], stems[k]) for r in human for k in _human_stems(r) if k in stems
    ]
    print("HumanEval", len(human), "stem matches:", matches)


if __name__ == "__main__":
    audit()
