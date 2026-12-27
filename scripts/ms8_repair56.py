"""Single-function repair evaluation for COG-EXP-057. No generation or WASI setup here."""

import hashlib
import re
from textwrap import indent

from scripts import ms8_wasi
from scripts.ms8_small_repairs import cases

_PANEL = cases()
_BLOCK = re.compile(r"\s*```python\r?\n(.*?\n)```\s*", re.DOTALL)


def prompts() -> list[tuple[str, str]]:
    return [
        (
            case.key,
            (
                f"{case.spec}\n\nStarter:\n```python\n{case.starter}```\n\n"
                f"Public assertion (candidate is your function):\n{case.public}\n\n"
                "Keep the signature unchanged. Return the complete corrected function "
                "in one fenced Python code block only. Label the block python."
            ),
        )
        for case in _PANEL
    ]


def _twice(source: str, assertions: str, entry: str) -> str:
    tests = "def check(candidate):\n" + indent(assertions, "    ") + "\n"
    first, second = (
        ms8_wasi.grade(source, tests, entry, ms8_wasi.ASSETS) for _ in range(2)
    )
    return first if first == second else "unstable"


def grade(texts: list[str]) -> list[dict[str, str]]:
    """Hash raw answers; report consensus WASI verdicts, never source or tests."""
    if (
        not isinstance(texts, list)
        or len(texts) != len(_PANEL)
        or not all(isinstance(t, str) for t in texts)
    ):
        raise ValueError("expected 24 generated strings in prompt order")

    rows = []
    for case, text in zip(_PANEL, texts, strict=True):
        public, full = "invalid", "not_run"
        block = _BLOCK.fullmatch(text)
        if block and text.count("```") == 2 and block[1].strip():
            source = block[1]
            public = _twice(source, case.public, case.entry)
            if public == "pass":
                full = _twice(source, case.public + "\n" + case.hidden, case.entry)
        rows.append(
            {
                "key": case.key,
                "difficulty": case.difficulty,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "public": public,
                "full": full,
            }
        )
    return rows
