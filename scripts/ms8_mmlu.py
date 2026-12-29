"""Pinned MMLU-Pro test data for the MS8 direct-choice screen (MIT per dataset card)."""

import hashlib
import io
from urllib.request import urlopen

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
TEST_URL = (
    f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{REVISION}/"
    "data/test-00000-of-00001.parquet"
)
TEST_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
LETTERS = "ABCDEFGHIJ"


def validate(row):
    index = row["answer_index"]
    if not (
        3 <= len(row["options"]) <= len(LETTERS)
        and 0 <= index < len(row["options"])
        and row["answer"] == LETTERS[index]
    ):
        raise ValueError(f"Invalid choices or answer for question {row['question_id']}")


def load_test() -> list[dict]:
    import pyarrow.parquet as pq

    with urlopen(TEST_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != TEST_SHA256:
        raise ValueError("MMLU-Pro test parquet checksum mismatch")
    columns = [
        "question_id",
        "question",
        "options",
        "answer",
        "answer_index",
        "category",
    ]
    return pq.read_table(io.BytesIO(data), columns=columns).to_pylist()
