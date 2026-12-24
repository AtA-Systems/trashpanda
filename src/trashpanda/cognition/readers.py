"""A whole-reader contract. No knowledge of tokenization or latent Slots."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Quote:
    """Half-open Python string indices into the *original* passage."""

    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class NoAnswer:
    """The reader declined. This is not a statement about the document."""


class ExtractiveReader(Protocol):
    @property
    def supports_no_answer(self) -> bool: ...

    def answer(self, passage: str, question: str) -> Quote | NoAnswer: ...


@dataclass(frozen=True, slots=True)
class Source:
    source_id: str
    url: str
    passage: str

    def __post_init__(self):
        if not all(
            isinstance(x, str) and x.strip()
            for x in (self.source_id, self.url, self.passage)
        ):
            raise ValueError("Source ID, URL and passage must be nonempty strings")


def render(
    source: Source, result: Quote | NoAnswer, *, supports_no_answer: bool
) -> dict:
    """Validate the citation, not the truth or relevance of its contents."""
    if type(supports_no_answer) is not bool:
        raise ValueError("Invalid no-answer capability")
    if type(result) is NoAnswer:
        if not supports_no_answer:
            raise ValueError("Reader declined without declaring no-answer support")
        return {"status": "no_answer", "message": "No answer returned"}
    if type(result) is not Quote:
        raise TypeError("Expected Quote or NoAnswer")
    a, b = result.start, result.end
    if (
        type(a) is not int
        or type(b) is not int
        or not 0 <= a < b <= len(source.passage)
    ):
        raise ValueError("Invalid quote range")
    if (
        not isinstance(result.text, str)
        or not result.text.strip()
        or source.passage[a:b] != result.text
    ):
        raise ValueError("Quote does not match the original passage")
    return {
        "status": "quote",
        "text": result.text,
        "citation": {
            "source_id": source.source_id,
            "url": source.url,
            "sha256": sha256(source.passage.encode("utf-8")).hexdigest(),
            "start": a,
            "end": b,
        },
    }


def cite(reader: ExtractiveReader, source: Source, question: str) -> dict:
    """Ask one question. Reader failures propagate; they are never abstentions."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    return render(
        source,
        reader.answer(source.passage, question),
        supports_no_answer=reader.supports_no_answer,
    )
