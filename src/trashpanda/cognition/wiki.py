"""Bounded offline Wikipedia host for COG-EXP-021. No live adapter or retries."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal

from .readers import ExtractiveReader, Source, cite


@dataclass(frozen=True, slots=True)
class Passage:
    ref: str
    title: str
    text: str
    url: str

    def __post_init__(self):
        if not all(
            type(s) is str and s.strip() for s in (self.ref, self.text, self.url)
        ):
            raise ValueError("Expected nonempty reference, prose and URL")
        if type(self.title) is not str:
            raise TypeError("Expected string title")


Hit = tuple[Passage, float]
Policy = Callable[[str, list[Hit], bool], int]
Status = Literal["read", "decline", "empty", "error", "invalid"]


@dataclass(frozen=True, slots=True)
class SearchTool:
    tool_id: str = "wikipedia.search"
    version: int = 1
    permission: str = "offline-read-only"
    max_calls: int = 1
    max_results: int = 5


SEARCH = SearchTool()


@dataclass(frozen=True, slots=True)
class Call:
    tool_id: str
    version: int
    args: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Read:
    ref: str


@dataclass(frozen=True, slots=True)
class Decline:
    pass


@dataclass(frozen=True, slots=True)
class Results:
    hits: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class Empty:
    pass


@dataclass(frozen=True, slots=True)
class Error:
    kind: str


@dataclass(frozen=True, slots=True)
class Decision:
    passage: Passage | None
    status: Status
    called: bool
    hits: list[Hit]
    trace: list[dict]


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


class Index:
    """One immutable split, with pilot insertion order as the tie breaker."""

    def __init__(self, passages: list[Passage]):
        self._sources = tuple(passages)
        if len({p.ref for p in self._sources}) != len(self._sources):
            raise ValueError("Duplicate passage reference")
        self._db = sqlite3.connect(":memory:")
        try:
            with self._db as db:
                db.execute("create virtual table docs using fts5(title,body)")
                db.executemany(
                    "insert into docs(rowid,title,body) values (?,?,?)",
                    ((i, p.title, p.text) for i, p in enumerate(self._sources)),
                )
            db.execute("pragma query_only=on")
        except Exception:
            self.close()
            raise

    def search(self, question: str) -> list[Hit]:
        tokens = words(question)
        if not tokens:
            return []
        expr = " OR ".join(
            '"' + w.replace('"', '""') + '"' for w in dict.fromkeys(tokens)
        )
        rows = self._db.execute(
            "select rowid, bm25(docs,2.0,1.0) as score from docs "
            "where docs match ? order by score,rowid limit ?",
            (expr, SEARCH.max_results),
        )
        return [(self._sources[i], -score) for i, score in rows]

    def close(self) -> None:
        self._db.close()


def always_search(question: str, candidates: list[Hit], local: bool) -> int:
    return len(candidates) if local else 0


def _valid_results(hits: list[Hit], local: Passage | None) -> bool:
    if type(hits) is not list or len(hits) > SEARCH.max_results:
        return False
    seen = set()
    for hit in hits:
        if type(hit) is not tuple or len(hit) != 2:
            return False
        p, score = hit
        if type(p) is not Passage or p.ref in seen:
            return False
        if local is not None and p.ref == local.ref and p != local:
            return False
        if type(score) is not float or not math.isfinite(score) or score <= 0:
            return False
        seen.add(p.ref)
    return True


def route(
    question: str, local: Passage | None, index: Index, policy: Policy
) -> Decision:
    """Resolve slots only against the current host-owned list, never policy data.

    The last slot means Call locally and Decline after search. With no local
    evidence the host issues the mandatory Call without consulting the policy.
    """
    trace: list[dict] = []
    hits: list[Hit] = []
    called = False

    def record(event: Call | Read | Decline | Results | Empty | Error) -> None:
        trace.append({"type": type(event).__name__, **asdict(event)})

    def fail(kind: str, status: Literal["error", "invalid"] = "invalid") -> Decision:
        record(Error(kind))
        return Decision(None, status, called, hits, trace)

    if type(question) is not str or not question.strip():
        return fail("question")
    if local is not None and type(local) is not Passage:
        return fail("local")

    # The two phases encode the budget: no Call action exists in phase two.
    for is_local in (True, False):
        if is_local and local is None:
            continue
        if not is_local:
            tokens = words(question)
            record(Call(SEARCH.tool_id, SEARCH.version, tuple(range(len(tokens)))))
            trace[-1].update(question=question, terms=tokens)
            called = True
            try:
                reply = index.search(question)
            except Exception as exc:  # noqa: BLE001 - isolate tool failures at the boundary
                return fail(f"search:{type(exc).__name__}", "error")
            if not _valid_results(reply, local):
                return fail("results")
            if not reply:
                record(Empty())
                return Decision(None, "empty", called, hits, trace)
            hits = reply.copy()
            record(Results(tuple((p.ref, score) for p, score in hits)))

        candidates = [(local, 0.0)] if is_local and local is not None else hits
        visible = candidates.copy()
        try:
            slot = policy(question, visible, is_local)
        except Exception as exc:  # noqa: BLE001 - surface policy failure without fallback
            return fail(f"policy:{type(exc).__name__}", "error")
        if len(visible) != len(candidates) or any(
            shown is not original for shown, original in zip(visible, candidates)
        ):
            return fail("mutated_candidates")
        if type(slot) is not int or not 0 <= slot <= len(candidates):
            return fail("slot")
        if slot < len(candidates):
            passage = candidates[slot][0]
            record(Read(passage.ref))
            return Decision(passage, "read", called, hits, trace)

    record(Decline())
    return Decision(None, "decline", called, hits, trace)


def answer(
    question: str,
    local: Passage | None,
    index: Index,
    policy: Policy,
    reader: ExtractiveReader,
) -> dict:
    """Notebook result: MS6 rendering plus source context and routing trace.

    Reader exceptions and contract violations propagate, never becoming refusals.
    """
    decision = route(question, local, index, policy)
    p = decision.passage
    if p is None:
        return {"status": decision.status, "trace": decision.trace}
    result = cite(reader, Source(p.ref, p.url, p.text), question)
    return {**result, "passage": asdict(p), "trace": decision.trace}
