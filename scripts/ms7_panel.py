"""Extract attributed, bounded source paragraphs from a pinned offline Wikimedia snapshot."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.ms7_prepare import Tokenizer, encode, fp, key, sha, subject, words, write

REV = "693ec78d0facb1bda16ed3356728f184cf2c4c83"
SNAP = "e3e80668bc6f7ad8e513e3a68e9e3c67d1ee35fa2c1ba8cfe8f17ef269a43b61"


def parts(nodes, section=""):
    for n in nodes:
        if n.get("type") == "section":
            yield from parts(n.get("has_parts") or [], n.get("name") or section)
        elif n.get("type") == "paragraph" and isinstance(n.get("value"), str):
            yield section, n["value"]


def sources(snapshot, tokenizer, retired):
    import pyarrow.parquet as pq

    if sha(snapshot) != SNAP:
        raise ValueError("snapshot")
    tok = Tokenizer.from_file(str(tokenizer))
    titles = set()
    marks = set()
    questions = set()
    for path in retired:
        d = json.loads(path.read_bytes())
        questions.update(
            key(i["question"]) for i in d.get("items", d.get("questions", []))
        )
        for title, text in d["passages"]:
            titles.add(subject(title))
            marks.update(fp(text))
        del d
    columns = [
        "name",
        "url",
        "identifier",
        "main_entity",
        "date_modified",
        "version.identifier",
        "license",
        "sections",
    ]
    docs = defaultdict(list)
    for batch in pq.ParquetFile(snapshot).iter_batches(
        batch_size=16, columns=columns, use_threads=False
    ):
        for a in batch.to_pylist():
            title = a["name"]
            entity = (a["main_entity"] or {}).get("identifier")
            rev = a["version"]["identifier"]
            if not (
                title
                and entity
                and rev
                and a["date_modified"]
                and a["sections"]
                and a["url"].startswith("https://en.wikipedia.org/wiki/")
                and any(l["identifier"] == "CC-BY-SA-4.0" for l in a["license"])
            ):
                continue
            if (
                subject(title) in titles
                or len(encode(tok, title)) > 24
                or title.startswith(("List of ", "Timeline of "))
            ):
                continue
            paragraphs = []
            for i, (section, text) in enumerate(parts(json.loads(a["sections"]))):
                if (
                    not 24 <= len(words(text)) <= 135
                    or len(encode(tok, text)) > 188
                    or fp(text) & marks
                    or not text.endswith((".", "!", "?"))
                    or "\n" in text
                ):
                    continue
                paragraphs.append({"section": section, "ordinal": i, "text": text})
                if len(paragraphs) == 12:
                    break
            if paragraphs:
                docs[entity].append(
                    {
                        "title": title,
                        "page": a["identifier"],
                        "entity": entity,
                        "rev": rev,
                        "date": str(a["date_modified"]),
                        "url": a["url"],
                        "paragraphs": paragraphs,
                    }
                )
    return {
        k: sorted(v, key=lambda x: x["rev"], reverse=True) for k, v in docs.items()
    }, questions


def materialize(snapshot, panel):
    """Reconstruct only the frozen excerpts. Never infer the source from a title alone."""
    import pyarrow.parquet as pq

    from trashpanda.cognition.wiki import Passage

    if sha(snapshot) != SNAP or panel["sha256"] != SNAP or panel["revision"] != REV:
        raise ValueError("snapshot identity")
    docs = {}
    wanted = defaultdict(list)
    for ref, m in panel["sources"].items():
        wanted[m["rev"]].append((ref, m))
    for batch in pq.ParquetFile(snapshot).iter_batches(
        batch_size=16,
        columns=[
            "name",
            "version.identifier",
            "identifier",
            "date_modified",
            "url",
            "sections",
            "main_entity",
        ],
        use_threads=False,
    ):
        for a in batch.to_pylist():
            rev = a["version"]["identifier"]
            if rev not in wanted:
                continue
            paras = list(parts(json.loads(a["sections"])))
            for ref, m in wanted[rev]:
                section, text = paras[m["ordinal"]]
                if (
                    m["page"] != a["identifier"]
                    or m["entity"] != a["main_entity"]["identifier"]
                    or m["title"] != a["name"]
                    or str(a["date_modified"]) != m["date"]
                    or m["url"] != a["url"]
                    or section != m["section"]
                    or len(text) != m["length"]
                    or hashlib.sha256(text.encode()).hexdigest() != m["sha256"]
                ):
                    raise ValueError("source mismatch")
                docs[ref] = Passage(
                    ref,
                    m["title"],
                    text,
                    f"https://en.wikipedia.org/w/index.php?oldid={rev}",
                )
    if docs.keys() != panel["sources"].keys():
        raise ValueError("missing paragraphs")
    return docs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("retired", nargs="+", type=Path)
    a = p.parse_args()
    docs, questions = sources(a.snapshot, a.tokenizer, a.retired)
    print(len(docs), len(questions))
    write(a.output, docs)
