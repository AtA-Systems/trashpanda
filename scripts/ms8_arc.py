"""AI2 ARC-Challenge test (allenai/ai2_arc, CC-BY-SA-4.0), relabeled by position."""

import hashlib
import io
from urllib.request import urlopen

from .ms8_mmlu import LETTERS

REVISION = "210d026faf9955653af8916fad021475a3f00453"
TEST_URL = (
    f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{REVISION}/"
    "ARC-Challenge/test-00000-of-00001.parquet"
)
TEST_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
N = 1172
# ms8_choice examples in parquet order, Qwen Instruct (ms8_aime), tokenizers 0.22.2.
INPUT_SHA = "eda0ec51226636c3b4ff69be0166884941489b0d620c479f13402fc42ed84853"
TOTAL_TOKENS = 79940


def load_test() -> list[dict]:
    with urlopen(TEST_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != TEST_SHA256:
        raise ValueError("ARC-Challenge test parquet checksum mismatch")

    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(data)).to_pylist()


def _normalize(row):
    choices = row["choices"]
    options, labels = choices["text"], choices["label"]
    if not isinstance(options, list) or not 3 <= len(options) <= 5:
        raise ValueError("invalid ARC-Challenge options")
    n = len(options)
    if (
        labels not in (list(LETTERS[:n]), list("12345"[:n]))
        or row["answerKey"] not in labels
    ):
        raise ValueError("invalid ARC-Challenge labels or key")
    if not all(
        isinstance(s, str) and s.strip() for s in (row["id"], row["question"], *options)
    ):
        raise ValueError("invalid ARC-Challenge ID or text")
    index = labels.index(row["answerKey"])
    return {
        "question_id": row["id"],
        "question": row["question"],
        "options": options,
        "answer_index": index,
        "answer": LETTERS[index],
        "category": "ARC-Challenge",
    }


def items() -> list[dict]:
    rows = [_normalize(row) for row in load_test()]
    # Some distinct IDs share question text. Never deduplicate by stem.
    if len(rows) != N or len({row["question_id"] for row in rows}) != N:
        raise ValueError("incomplete or duplicate ARC-Challenge IDs")
    return rows
