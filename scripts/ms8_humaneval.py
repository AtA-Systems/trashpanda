"""Original OpenAI HumanEval (MIT). Fetch on demand; never execute answers."""

import gzip
import hashlib
import json
import re
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/openai/human-eval/"
    "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
)
# SHA-256 of the upstream gzip file, before decompression.
SHA = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
_TASK_IDS = tuple(f"HumanEval/{i}" for i in range(164))
_FIELDS = {"task_id", "prompt", "entry_point", "test", "canonical_solution"}


def items() -> list[dict]:
    """Return all original records in numeric task order or fail closed."""
    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("HumanEval input digest mismatch")

    by_id = {}
    for line in gzip.decompress(data).splitlines():
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or row.keys() != _FIELDS
            or not all(isinstance(v, str) and v.strip() for v in row.values())
        ):
            raise ValueError("invalid HumanEval record")
        task_id = row["task_id"]
        if task_id in by_id:
            raise ValueError(f"duplicate task: {task_id}")
        by_id[task_id] = row
    if by_id.keys() != set(_TASK_IDS):
        raise ValueError("expected HumanEval/0 through HumanEval/163")
    return [by_id[key] for key in _TASK_IDS]


def prompt(row: dict) -> str:
    return (
        f"Return the complete Python function {row['entry_point']}, including its "
        "signature and any necessary imports. Return only Python code, without "
        "explanation.\n\n" + row["prompt"]
    )


_FENCE = re.compile(
    r"^[ \t]*```([^`\n]*)\n(.*?)^[ \t]*```[ \t\r]*$", re.MULTILINE | re.DOTALL
)


def extract(text: str, row: dict) -> str:
    """Keep the whole definition. Do not repair or evaluate a missing signature."""
    # Do not grade a draft inside an explicit reasoning section.
    text = text.rsplit("</think>", 1)[-1]
    if "<think>" in text:
        return ""
    unlabelled = None
    for match in _FENCE.finditer(text):
        language = match[1].strip().lower()
        if language in {"python", "python3", "py"}:
            return match[2].strip()
        if not language and unlabelled is None:
            unlabelled = match[2]
    return (text if unlabelled is None else unlabelled).strip()
