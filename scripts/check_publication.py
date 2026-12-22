"""Validate the research record offline and regenerate its two indexes."""

import argparse
import csv
from itertools import product
import hashlib
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "docs/research"
RECORD = RESEARCH / "record"

STUDY_TEXT = r"COG-EXP-[0-9]{3}[A-Z0-9]*"
STUDY_ID = re.compile(rf"^{STUDY_TEXT}$")
JOURNAL_ID = re.compile(r"^COG-J-[0-9]{3}$")
QUESTION_ID = re.compile(r"^COG-RQ-[0-9]{3}$")
MILESTONE_FILE = re.compile(r"^ms(0[1-9]|[1-9][0-9])\.md$")
MILESTONE_ID = re.compile(r"^MS([1-9][0-9]*)$")
MILESTONE_HEADINGS = ("Question", "Test", "Observations", "Limits", "Decision", "Evidence")

# These files predate the contract. They remain readable, but do not authorize
# another page with the same arbitrary name.
LEGACY_ROOT_FILES = {
    "architecture.md", "contribute.md", "experiments.md", "findings.md",
    "history.md", "journal.md", "language-acquisition.md", "language-reviews.md",
    "ms4-advice.md", "ms5-preflight.md", "ms5.md", "publications.md",
    "reproduce.md", "roadmap.md", "understand.md", "publishing.md",
}
LEGACY_RECORD_FILES = {
    "COG-MS-001-Comparison.md", "COG-MS-001-Results.md", "COG-MS-002-Results.md",
    "COG-MS-004-Results.md", "Cognition-Component-Studies.md",
    "Cognition-Questions.md", "Cognition-Reasoning-Studies.md",
    "Cognition-Roadmap.md", "Cognition.md", "Research-Connections.md",
}
LEGACY_EVIDENCE_FILES = {"15.md", "16.md", "17.md", "18ab.md", "18xy.md", "18z.md", "ms5.md"}
LEGACY_EXPERIMENT_FILES = {
    "cognition-16a.md", "cognition-16b.md", "cognition-16c.md", "cognition-16d.md",
    "cognition-17a.md", "cognition-17b.md", "cognition-17b2.md", "cognition-17d.md",
    "cognition-17v.md", "cognition-17vc.md", "cognition-18-bank.md", "cognition-18-human.md",
    "cognition-18-synthesis.md", "cognition-18.md", "cognition-18b.md", "cognition-18b2.md",
    "cognition-18x.md", "cognition-18y.md", "cognition-18z-benchmark.md", "cognition-18z.md",
    "cognition-ms5b1.md", "cognition-ms5b2-recovery.md", "cognition-ms5b2.md",
    "cognition-ms5b2a.md", "cognition-ms5b2b.md", "cognition-ms5c.md",
    "cognition-ms5c1-fit.md", "cognition-ms5c1-run.md", "cognition-ms5c1.md",
    "cognition-ms5c2.md", "cognition-ms5c3-probe.md", "cognition-ms5c3.md",
    "cognition-ms5c4.md", "cognition-ms5d-preflight.md", "cognition-ms5d-run.md",
    "cognition-ms5d.md", "cognition-ms5e0.md", "cognition-ms5e0b.md",
    "cognition-ms5e1-run.md", "cognition-ms5e1.md", "cognition-ms5e2-context.md",
    "cognition-ms5e2-language.md", "cognition-ms5e2-review.md", "cognition-ms5e2-symbolic.md",
    "cognition-ms5e2.md", "cognition-ms5ew.md", "cognition-ms5ew0.md",
    "cognition-ms5ew1.md", "cognition-ms5ew2.md", "cognition-ms5ew3-data.md",
    "cognition-ms5ew3-run.md", "cognition-ms5ew3.md",
}
LEGACY_REPORT_FILES = {
    "15.md", "16.md", "17.md", "18ab.md", "18xy.md", "18z-t4-benchmark.md", "18z.md",
    "ms5a.md", "ms5b1-audit.md", "ms5b1.md", "ms5b2.md", "ms5b2a.md", "ms5b2b.md",
    "ms5c-preflight.md", "ms5c1.md", "ms5c2.md", "ms5c3.md", "ms5c4-inventory.md",
    "ms5c4.md", "ms5d.md", "ms5e0-review.md", "ms5e0.md", "ms5e0b.md",
    "ms5e1-inventory.md", "ms5e1-review.md", "ms5e1.md", "ms5e2-context.md",
    "ms5e2-forensics.md", "ms5e2-language.md", "ms5e2-symbolic.md", "ms5ew-capacity.md",
    "ms5ew1.md", "ms5ew2.md",
}
LEGACY_REPORT_DIRS = {"16", "17", "18ab"}
LEGACY_REPORT_CHILDREN = {
    "16": {"a.csv", "b.csv", "c.csv", "d.csv"},
    "17": {"aggregates.json"},
    "18ab": {"aggregates.json"},
}

# Historical panels mention these IDs without an owner page in this checkout.
LEGACY_EXTERNAL_IDS = {"COG-EXP-014F", "COG-EXP-014G", "COG-EXP-014H"}
CANONICAL_RESEARCH_DIRS = {"record", "evidence", "milestones"}
STATUSES = {
    "Proposed", "Planned", "Running", "Complete", "Deferred", "Superseded",
    "Corrected", "Open", "Reported", "Retrospective", "Mixed results",
    "Inconclusive convergence",
}
NO_RESULT_STATUSES = {"Proposed", "Planned", "Running", "Deferred", "Open"}

STUDY_FILE = re.compile(rf"^{STUDY_TEXT}\.md$")
JOURNAL_FILE = re.compile(r"^COG-J-[0-9]{3}\.md$")
RESOURCE_FILE = re.compile(
    rf"^(?P<owner>{STUDY_TEXT})-(?P<kind>protocol|report|evidence)"
    r"(?P<change>-(?:correction|amendment)-[0-9]{2})?\.md$"
)
RESOURCE_FILES = {
    "protocol": re.compile(
        rf"^(?P<owner>{STUDY_TEXT})-protocol\.md$"
    ),
    "report": re.compile(
        rf"^(?P<owner>{STUDY_TEXT})-report\.md$"
    ),
    "evidence": re.compile(
        rf"^(?P<owner>{STUDY_TEXT})-evidence"
        r"(?P<change>-(?:correction|amendment)-[0-9]{2})?\.md$"
    ),
}
RAW_ID = re.compile(r"(?<![A-Za-z0-9-])(?:COG-EXP|COG-J|COG-RQ)-[A-Za-z0-9]+")


def markdown_links(text):
    """Yield destinations from ordinary Markdown links."""

    return re.findall(r"\]\(([^)\s]+)", text)


def _markdown_prose(text):
    return re.sub(r"```.*?```|~~~.*?~~~|`[^`\n]+`", "", text, flags=re.S)


def _local_target(page, destination):
    destination = destination.split("#", 1)[0]
    if not destination or "://" in destination or destination.startswith("mailto:"):
        return None
    return (page.parent / destination).resolve()


def _is_evidence_target(page, destination):
    target = _local_target(page, destination)
    return target is not None and (
        target.is_relative_to(RESEARCH / "evidence") or target.is_relative_to(ROOT / "historical")
    )


def _catalogue_evidence(page, text):
    """Return unique evidence links, normalized for the generated catalogue."""

    result = []
    seen = set()
    for destination in markdown_links(_markdown_prose(text)):
        if not _is_evidence_target(page, destination):
            continue
        target = _local_target(page, destination)
        canonical = target.parent if target.is_file() and target.name.lower() == "readme.md" else target
        relative = os.path.relpath(canonical, RESEARCH).replace(os.sep, "/")
        if relative not in seen:
            result.append(relative)
            seen.add(relative)
    return result


def check_roads():
    """Check the frozen 12B receipt without changing it."""

    path = ROOT / "historical/reports/cognition/slot-fidelity"
    manifest = json.loads((path / "complete.json").read_bytes())
    files = {"plan.json": manifest["plan"], **manifest["files"]}
    required = {"plan.json", "summary.json", *(f"seed-{i}.json" for i in range(3))}
    if set(files) != required:
        raise ValueError("12B evidence inventory changed")
    for name, expected in files.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"12B digest mismatch: {name}")
    summary = json.loads((path / "summary.json").read_bytes())
    scores = [f"{summary['groups'][group]['scores']['anchor']:.2%}" for group in ("converge", "fork")]
    pairs = summary["fork_pairs"]["anchor"]
    count = f"{pairs['both']}/{pairs['n']}"
    if (*scores, count) != ("96.88%", "46.53%", "20/576"):
        raise ValueError("12B measurements disagree with the published finding")
    print(f"12B: {scores[0]} convergent, {scores[1]} fork, {count} both correct")


def check_readers():
    """Check the frozen 18Z aggregate without rerunning a model."""

    path = ROOT / "reports/cognition/18z-counts.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "d961a3563ae28f42c85d2ca85895dc867ec679e3c8b9d9a4601c1a531e93205b":
        raise ValueError("18Z aggregate digest mismatch")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product("SWD", ("18001", "18002", "18003"), ("en", "es"),
                           ("location", "transfer", "pos", "sense", "activity")))
    passage = dict.fromkeys("SWD", 0)
    answers = dict.fromkeys("SWD", 0)
    for row in rows:
        arm = row["arm"]
        expected.remove((arm, row["start"], row["language"], row["family"]))
        passage[arm] += sum(int(row[f"uh_frame_{i}"]) for i in range(16))
        answers[arm] += int(row["answers_selected"])
    if expected or list(passage.values()) != [621, 725, 731] or list(answers.values()) != [986, 1128, 1151]:
        raise ValueError("18Z counts disagree with the published finding")
    print("18Z selected (paired passage / both answers): " + ", ".join(
        f"{arm} {passage[arm]}/1920 / {answers[arm]}/1920" for arm in "SWD"))


def _record_metadata(page, text):
    matches = re.findall(
        rf"^\*\*({STUDY_TEXT}) · (MS[1-9][0-9]*) · ([^*]+?)\*\*(?:\s|$)", text, re.M
    )
    if len(matches) != 1 or matches[0][0] != page.stem:
        raise ValueError(f"Missing, duplicate or mismatched study ID: {page}")
    code, milestone, status = matches[0]
    status = status.strip()
    if status not in STATUSES:
        raise ValueError(f"Unknown study status in {page}: {status}")
    return code, milestone, status


def _experiments_dir():
    return ROOT / "docs/experiments"


def _reports_dir():
    return ROOT / "reports/cognition"


def _new_resource_pages():
    roots = (
        (_experiments_dir(), LEGACY_EXPERIMENT_FILES, "protocol"),
        (_reports_dir(), LEGACY_REPORT_FILES, "report"),
        (RESEARCH / "evidence", LEGACY_EVIDENCE_FILES, "evidence"),
    )
    for directory, legacy, kind in roots:
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.is_file() and path.name not in legacy and RESOURCE_FILES[kind].fullmatch(path.name):
                yield path


def check_naming():
    """Reject new filename styles while allowing the recorded legacy inventory."""

    for path in RESEARCH.iterdir():
        if path.is_dir() and path.name not in CANONICAL_RESEARCH_DIRS:
            raise ValueError(f"Unregistered research directory: {path.relative_to(ROOT)}")
        if path.is_file() and path.name not in LEGACY_ROOT_FILES:
            raise ValueError(f"Unregistered research filename: {path.relative_to(ROOT)}")

    if RECORD.is_dir():
        for path in RECORD.iterdir():
            if not path.is_file() or path.suffix != ".md":
                raise ValueError(f"Record must be a Markdown file: {path}")
            if path.name not in LEGACY_RECORD_FILES and not (
                STUDY_FILE.fullmatch(path.name) or JOURNAL_FILE.fullmatch(path.name)
            ):
                raise ValueError(f"Unregistered record filename: {path}")

    evidence = RESEARCH / "evidence"
    if evidence.is_dir():
        for path in evidence.iterdir():
            if not path.is_file() or path.suffix != ".md":
                raise ValueError(f"Evidence must be a Markdown file: {path}")
            if path.name not in LEGACY_EVIDENCE_FILES and not RESOURCE_FILES["evidence"].fullmatch(path.name):
                raise ValueError(f"Evidence filename must include its COG-EXP owner: {path}")

    experiments = _experiments_dir()
    if experiments.is_dir():
        for path in experiments.iterdir():
            if path.is_dir() or not path.is_file() or path.suffix != ".md":
                raise ValueError(f"Experiment protocol must be a root Markdown file: {path}")
            if path.name not in LEGACY_EXPERIMENT_FILES and not RESOURCE_FILES["protocol"].fullmatch(path.name):
                raise ValueError(f"Protocol filename must include its COG-EXP owner: {path}")

    reports = _reports_dir()
    if reports.is_dir():
        for path in reports.iterdir():
            if path.is_dir() and path.name not in LEGACY_REPORT_DIRS:
                raise ValueError(f"Unregistered report directory: {path}")
            if path.is_dir():
                for child in path.iterdir():
                    if child.is_dir() or child.name not in LEGACY_REPORT_CHILDREN[path.name]:
                        raise ValueError(f"Unregistered legacy report file: {child}")
            if path.is_file() and path.suffix == ".md" and path.name not in LEGACY_REPORT_FILES and not RESOURCE_FILES["report"].fullmatch(path.name):
                raise ValueError(f"Report filename must include its COG-EXP owner: {path}")

    milestones = RESEARCH / "milestones"
    if milestones.is_dir():
        for path in milestones.iterdir():
            if not path.is_file() or not MILESTONE_FILE.fullmatch(path.name):
                raise ValueError(f"Milestone filename must be msNN.md: {path}")


def check_records():
    """Validate stable IDs, metadata, evidence ownership and references."""

    studies = {}
    journals = {}
    for page in sorted(RECORD.glob("*.md")):
        text = page.read_text()
        if page.name in LEGACY_RECORD_FILES:
            continue
        if STUDY_FILE.fullmatch(page.name):
            code, milestone, status = _record_metadata(page, text)
            if int(milestone[2:]) not in discover_milestones():
                raise ValueError(f"Study names an unknown milestone: {page}")
            if code in studies:
                raise ValueError(f"Duplicate study ID: {code}")
            studies[code] = page
            evidence = _catalogue_evidence(page, text)
            if status not in NO_RESULT_STATUSES and not evidence:
                raise ValueError(f"Study has no evidence link: {page}")
            for destination in markdown_links(_markdown_prose(text)):
                target = _local_target(page, destination)
                if target is None or not target.is_relative_to(RESEARCH / "evidence"):
                    continue
                match = RESOURCE_FILES["evidence"].fullmatch(target.name)
                if match and match.group("owner") != code:
                    raise ValueError(f"Evidence link owner disagrees with study: {page}")
        elif JOURNAL_FILE.fullmatch(page.name):
            if f"[{page.stem} · Journal]" not in text:
                raise ValueError(f"Missing journal ID link: {page}")
            if page.stem in journals:
                raise ValueError(f"Duplicate journal ID: {page.stem}")
            journals[page.stem] = page

    question_register = RECORD / "Cognition-Questions.md"
    if not question_register.is_file():
        raise ValueError(f"Missing question register: {question_register}")
    questions = re.findall(r"^\|\s*(COG-RQ-[0-9]+)\s*\|", question_register.read_text(), re.M)
    if not questions:
        raise ValueError("Question register has no COG-RQ-### rows")
    if len(questions) != len(set(questions)):
        raise ValueError("Question register contains a duplicate question ID")
    for question in questions:
        if not QUESTION_ID.fullmatch(question):
            raise ValueError(f"Question ID must be COG-RQ-###: {question}")

    owned = set(studies) | set(journals) | set(questions)
    managed = [*studies.values(), *journals.values(), *(RESEARCH / "milestones").glob("ms*.md")]
    managed.extend(_new_resource_pages())
    for page in managed:
        for token in RAW_ID.findall(page.read_text()):
            if token.startswith("COG-EXP-"):
                valid = STUDY_ID.fullmatch(token)
            elif token.startswith("COG-J-"):
                valid = JOURNAL_ID.fullmatch(token)
            else:
                valid = QUESTION_ID.fullmatch(token)
            if not valid:
                raise ValueError(f"Malformed research ID in {page}: {token}")
            if token not in owned and token not in LEGACY_EXTERNAL_IDS:
                raise ValueError(f"Reference to an unowned research ID in {page}: {token}")

    return studies, journals, set(questions)


def check_resource_relationships(studies, journals, questions):
    """Require the filename and Owner line to name the same existing study."""

    owner_pattern = re.compile(
        rf"^\s*Owner:\s*(?:\[(?P<link>{STUDY_TEXT})\]\([^)]*\)|(?P<plain>{STUDY_TEXT}))"
        r"(?![A-Za-z0-9-])",
        re.M,
    )
    change_pattern = re.compile(r"^\s*(?:Corrects|Amends):\s*.*?(COG-(?:EXP|J|RQ)-[0-9]{3}[A-Z0-9]*)\b", re.M)
    for page in _new_resource_pages():
        match = RESOURCE_FILE.fullmatch(page.name)
        owner = match.group("owner")
        text = page.read_text()
        line = owner_pattern.search(text)
        declared_owner = line.group("link") or line.group("plain") if line else None
        if declared_owner not in studies:
            raise ValueError(f"Resource must declare an owned study with Owner: {page}")
        if declared_owner != owner:
            raise ValueError(f"Resource filename and Owner disagree: {page}")
        if match.group("change"):
            changed = change_pattern.search(text)
            if not changed or changed.group(1) != owner:
                raise ValueError(f"Correction or amendment must name its owner: {page}")


def discover_milestones():
    directory = RESEARCH / "milestones"
    pages = {}
    if directory.is_dir():
        for page in directory.iterdir():
            match = MILESTONE_FILE.fullmatch(page.name)
            if match:
                pages[int(match.group(1))] = page
    return pages


def check_milestones():
    """Require uniform milestone pages, baseline 1..5, and roadmap links."""

    directory = RESEARCH / "milestones"
    if not directory.is_dir():
        raise ValueError(f"Missing milestone directory: {directory}")
    pages = discover_milestones()
    missing = sorted(set(range(1, 6)) - set(pages))
    if missing:
        raise ValueError(f"Missing baseline milestone page(s): {', '.join(f'MS{i}' for i in missing)}")
    expected = set(range(1, max(pages) + 1))
    if set(pages) != expected:
        missing = sorted(expected - set(pages))
        raise ValueError(f"Milestone sequence has a gap: {', '.join(f'MS{i}' for i in missing)}")

    for number, page in sorted(pages.items()):
        text = page.read_text()
        milestone = f"MS{number}"
        if not re.search(rf"^#\s+{milestone}(?:\s|$|[·—-])", text, re.M):
            raise ValueError(f"Milestone title must match {milestone}: {page}")
        headings = tuple(re.findall(r"^##\s+(.+?)\s*$", text, re.M))
        if headings != MILESTONE_HEADINGS:
            raise ValueError(f"Milestone headings must be exactly Question/Test/Observations/Limits/Decision/Evidence in order: {page}")

    roadmap = RESEARCH / "roadmap.md"
    if not roadmap.is_file():
        raise ValueError(f"Missing roadmap: {roadmap}")
    roadmap_text = roadmap.read_text()
    links = {destination.split("#", 1)[0] for destination in markdown_links(_markdown_prose(roadmap_text))}
    for page in pages.values():
        expected_link = f"milestones/{page.name}"
        if expected_link not in links:
            raise ValueError(f"Roadmap must link the canonical milestone page: {page.name}")
    current = re.search(r"^\*\*Current stage.*$", roadmap_text, re.M)
    if current and not any(link in current.group(0) for link in links if link.startswith("milestones/")):
        raise ValueError("Roadmap current stage must use a canonical milestone link")


def check_research_schema():
    check_naming()
    check_milestones()
    studies, journals, questions = check_records()
    check_resource_relationships(studies, journals, questions)
    return studies, journals, questions


def _title(text, fallback):
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _display_title(text, fallback):
    title = _title(text, fallback)
    return re.sub(r"^(?:Journal\s+\d+|COG-J-\d+|\d+)\s*[·—-]\s*", "", title)


def _milestone_numbers(studies):
    numbers = set(discover_milestones())
    for milestone in studies:
        match = MILESTONE_ID.fullmatch(milestone)
        if not match or int(match.group(1)) not in numbers:
            raise ValueError(f"Study names an unknown milestone: {milestone}")
    return sorted(numbers)


def _evidence_cell(links):
    cells = []
    for link in links:
        path = Path(link.split("#", 1)[0])
        label = path.name or path.parent.name
        if label.lower() == "readme.md":
            label = path.parent.name
        if label.endswith(".md"):
            label = label[:-3]
        cells.append(f"[{label}]({link})")
    return "<br>".join(cells) or "—"


def indexes():
    """Yield the generated catalogue and journal content."""

    studies = {}
    for page in sorted(RECORD.glob("COG-EXP-*.md")):
        text = page.read_text()
        code, milestone, status = _record_metadata(page, text)
        title = re.sub(r"^(?:Experiment\s+)?\d+\w*\s*[·—-]\s*", "", _title(text, code))
        studies.setdefault(milestone, []).append(
            f"| [{code}](record/{page.name}) | {title} | {status} | {_evidence_cell(_catalogue_evidence(page, text))} |"
        )

    numbers = _milestone_numbers(studies)
    experiments = [
        "# Experiment catalogue", "",
        "The programme studies performant modular architecture; bilingual inputs are test cases.",
        "All entries are provisional experiment records; none is a reviewed finding.", "",
        "Milestones: " + " · ".join(f"[MS{i}](milestones/ms{i:02d}.md)" for i in numbers), "",
        "[Publishing conventions](publishing.md) · [Reproduce](reproduce.md) · [Journal](journal.md) · [Limits](findings.md)",
    ]
    for number in numbers:
        milestone = f"MS{number}"
        experiments.extend([
            "", f"## [{milestone}](milestones/ms{number:02d}.md)", "",
            "| Study | Question | Status | Evidence |",
            "| --- | --- | --- | --- |",
            *studies.get(milestone, []),
        ])

    journal = [
        "# Research journal", "",
        "| Entry | Topic |", "| --- | --- |",
    ]
    for page in sorted(RECORD.glob("COG-J-*.md"), reverse=True):
        journal.append(f"| [{page.stem}](record/{page.name}) | {_display_title(page.read_text(), page.stem)} |")

    yield RESEARCH / "experiments.md", "\n".join(experiments) + "\n"
    yield RESEARCH / "journal.md", "\n".join(journal) + "\n"


def check_local_links():
    pages = [
        *RESEARCH.rglob("*.md"), *_new_resource_pages(), ROOT / "README.md",
        ROOT / "CONTRIBUTING.md", ROOT / "docs/start-here.md",
    ]
    for page in pages:
        prose = _markdown_prose(page.read_text())
        for destination in markdown_links(prose):
            target = _local_target(page, destination)
            if target is not None and not target.exists():
                raise ValueError(f"Broken link from {page}: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    check_roads()
    check_readers()
    check_research_schema()
    for path, content in indexes():
        if args.write:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError(f"Stale {path.name}: run uv run --no-project python scripts/check_publication.py --write")
    inventory = json.loads((ROOT / "scripts/wiki-import.json").read_text())
    for entry in inventory["pages"].values():
        if not (ROOT / entry["destination"]).is_file():
            raise ValueError(f"Missing migrated page: {entry['destination']}")
    check_local_links()
    print("Research indexes, naming, schema, page map and local links verified.")


if __name__ == "__main__":
    main()
