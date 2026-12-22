"""Focused regression tests for the offline publication contract."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

CHECKER = Path(__file__).parents[1] / "scripts/check_publication.py"
SPEC = spec_from_file_location("publication_checker", CHECKER)
publication = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(publication)


def _tree(monkeypatch, tmp_path):
    root = tmp_path
    research = root / "docs/research"
    record = research / "record"
    (research / "evidence").mkdir(parents=True)
    record.mkdir()
    monkeypatch.setattr(publication, "ROOT", root)
    monkeypatch.setattr(publication, "RESEARCH", research)
    monkeypatch.setattr(publication, "RECORD", record)
    return root, research, record


def _milestones(research, last=5):
    directory = research / "milestones"
    directory.mkdir()
    for number in range(1, last + 1):
        headings = "\n\n".join(f"## {heading}\n\nPending." for heading in publication.MILESTONE_HEADINGS)
        (directory / f"ms{number:02d}.md").write_text(f"# MS{number} · Test\n\n{headings}\n")
    links = " ".join(f"[MS{number}](milestones/ms{number:02d}.md)" for number in range(1, last + 1))
    (research / "roadmap.md").write_text(
        f"**Current stage · [MS{last}](milestones/ms{last:02d}.md)**\n\n{links}\n"
    )


def _records(record, research):
    (record / "Cognition-Questions.md").write_text(
        "# Questions\n\n| ID | Question | Next decision |\n|---|---|---|\n"
        "| COG-RQ-025 | Does the core remain interchangeable? | pending |\n"
    )
    (research / "evidence" / "COG-EXP-020A-evidence.md").write_text(
        "# Evidence\n\nOwner: [COG-EXP-020A](../record/COG-EXP-020A.md)\n"
    )
    (record / "COG-EXP-020A.md").write_text(
        "# Does the core remain interchangeable?\n\n"
        "**COG-EXP-020A · MS5 · Complete**\n\n"
        "[Evidence](../evidence/COG-EXP-020A-evidence.md) · COG-RQ-025\n"
    )
    (record / "COG-J-062.md").write_text(
        "# Journal 062 · Core swap\n\n"
        "[COG-J-062 · Journal](../journal.md) · COG-RQ-025\n"
    )


def test_stable_id_patterns_are_strict():
    assert publication.STUDY_ID.fullmatch("COG-EXP-020A2")
    assert publication.JOURNAL_ID.fullmatch("COG-J-062")
    assert publication.QUESTION_ID.fullmatch("COG-RQ-025")
    assert not publication.STUDY_ID.fullmatch("COG-EXP-20")
    assert not publication.STUDY_ID.fullmatch("COG-EXP-020a")
    assert not publication.JOURNAL_ID.fullmatch("COG-J-62")


def test_schema_accepts_canonical_records_and_uniform_milestones(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)

    studies, journals, questions = publication.check_research_schema()

    assert set(studies) == {"COG-EXP-020A"}
    assert set(journals) == {"COG-J-062"}
    assert questions == {"COG-RQ-025"}


def test_future_milestones_are_discovered_without_code_changes(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research, last=6)

    publication.check_research_schema()
    catalogue = dict(publication.indexes())[research / "experiments.md"]

    assert "## [MS6](milestones/ms06.md)" in catalogue


def test_milestone_gaps_are_rejected(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research, last=6)
    (research / "milestones/ms03.md").unlink()

    with pytest.raises(ValueError, match="gap|baseline"):
        publication.check_milestones()


def test_noncanonical_new_filename_is_rejected(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    (research / "evidence" / "CoreSwap.md").write_text("# Wrong style\n")

    with pytest.raises(ValueError, match="COG-EXP owner"):
        publication.check_naming()


def test_parallel_research_protocol_directory_is_rejected(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    (research / "protocols").mkdir()

    with pytest.raises(ValueError, match="Unregistered research directory"):
        publication.check_naming()


def test_resource_role_is_tied_to_its_directory(monkeypatch, tmp_path):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    experiments = root / "docs/experiments"
    experiments.mkdir(parents=True)
    (experiments / "COG-EXP-020A-report.md").write_text("# Wrong location\n")

    with pytest.raises(ValueError, match="Protocol filename"):
        publication.check_naming()


@pytest.mark.parametrize(
    ("directory", "filename", "message"),
    [
        ("docs/experiments", "COG-EXP-020A-protocol-amendment-01.md", "Protocol filename"),
        ("reports/cognition", "COG-EXP-020A-report-correction-01.md", "Report filename"),
        ("docs/research/evidence", "COG-EXP-020A-evidence-amendment.md", "Evidence filename"),
    ],
)
def test_changes_are_numbered_evidence_only(monkeypatch, tmp_path, directory, filename, message):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    path = root / directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Invalid change\n")

    with pytest.raises(ValueError, match=message):
        publication.check_naming()


def test_owner_parser_does_not_skip_to_a_later_sample_id(monkeypatch, tmp_path):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    experiments = root / "docs/experiments"
    experiments.mkdir(parents=True)
    (experiments / "COG-EXP-020A-protocol.md").write_text(
        "# Protocol\n\nOwner: COG-EXP-20 (sample COG-EXP-020A)\n"
    )

    with pytest.raises(ValueError, match="Owner"):
        publication.check_resource_relationships(
            {"COG-EXP-020A": record / "COG-EXP-020A.md"}, {}, set()
        )


def test_study_cannot_use_another_new_studys_evidence(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    (record / "COG-EXP-020B.md").write_text(
        "# Another study\n\n**COG-EXP-020B · MS5 · Proposed**\n"
    )
    (research / "evidence" / "COG-EXP-020B-evidence.md").write_text(
        "# Evidence\n\nOwner: COG-EXP-020B\n"
    )
    page = record / "COG-EXP-020A.md"
    page.write_text(page.read_text().replace("COG-EXP-020A-evidence", "COG-EXP-020B-evidence"))

    with pytest.raises(ValueError, match="Evidence link owner"):
        publication.check_records()


def test_local_links_scan_new_resources_but_ignore_fenced_links(monkeypatch, tmp_path):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    experiments = root / "docs/experiments"
    reports = root / "reports/cognition"
    experiments.mkdir(parents=True)
    reports.mkdir(parents=True)
    protocol = experiments / "COG-EXP-020A-protocol.md"
    report = reports / "COG-EXP-020A-report.md"
    fenced = "Owner: COG-EXP-020A\n\n```\n[missing](missing.md)\n```\n"
    protocol.write_text(fenced)
    report.write_text(fenced)
    for path in (root / "README.md", root / "CONTRIBUTING.md", root / "docs/start-here.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    (research / "experiments.md").write_text("")
    (research / "journal.md").write_text("")

    publication.check_local_links()
    report.write_text("Owner: COG-EXP-020A\n\n[missing](missing.md)\n")
    with pytest.raises(ValueError, match="COG-EXP-020A-report.md"):
        publication.check_local_links()
    report.write_text(fenced)
    protocol.write_text("Owner: COG-EXP-020A\n\n[missing](missing.md)\n")
    with pytest.raises(ValueError, match="COG-EXP-020A-protocol.md"):
        publication.check_local_links()


def test_legacy_report_subtree_does_not_allow_new_files(monkeypatch, tmp_path):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    historical = root / "reports/cognition/16"
    historical.mkdir(parents=True)
    (historical / "a.csv").write_text("")
    (historical / "new.md").write_text("# Bypass\n")

    with pytest.raises(ValueError, match="legacy report file"):
        publication.check_naming()


def test_unowned_diagnostic_id_is_rejected(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    (research / "evidence" / "COG-EXP-020A-evidence.md").write_text(
        "# Evidence\n\nOwner: COG-EXP-020A\nCOG-EXP-999\n"
    )

    with pytest.raises(ValueError, match="unowned research ID"):
        publication.check_records()


def test_new_resource_requires_matching_owner_and_supports_amendment(monkeypatch, tmp_path):
    root, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    experiments = root / "docs/experiments"
    experiments.mkdir(parents=True)
    (experiments / "COG-EXP-020A-protocol.md").write_text("# Protocol\n\nQuestion: COG-RQ-025\n")

    studies, journals, questions = publication.check_records()
    with pytest.raises(ValueError, match="Owner"):
        publication.check_resource_relationships(studies, journals, questions)

    (experiments / "COG-EXP-020A-protocol.md").write_text("# Protocol\n\nOwner: COG-EXP-020A\n")
    (research / "evidence" / "COG-EXP-020A-evidence-amendment-01.md").write_text(
        "# Amendment\n\nOwner: COG-EXP-020A\nAmends: COG-EXP-020A\n"
    )
    publication.check_resource_relationships(studies, journals, questions)


def test_generated_indexes_are_compact_and_journal_numbers_are_not_doubled(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    generated = dict(publication.indexes())

    catalogue = generated[research / "experiments.md"]
    assert "| Study | Question | Status | Evidence |" in catalogue
    assert "Outcome" not in catalogue
    assert catalogue.count("provisional experiment records") == 1
    assert "[evidence]" not in catalogue
    assert "[COG-EXP-020A-evidence](evidence/COG-EXP-020A-evidence.md)" in catalogue

    journal = generated[research / "journal.md"]
    assert "Core swap" in journal
    assert "Journal 062 ·" not in journal
    assert "[COG-J-062](record/COG-J-062.md)" in journal


def test_wrong_study_metadata_id_is_rejected(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    page = record / "COG-EXP-020A.md"
    page.write_text(page.read_text().replace("COG-EXP-020A ·", "COG-EXP-020a ·"))

    with pytest.raises(ValueError, match="study ID"):
        publication.check_records()


def test_study_must_reference_a_discovered_milestone(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    page = record / "COG-EXP-020A.md"
    page.write_text(page.read_text().replace("MS5", "MS6"))

    with pytest.raises(ValueError, match="unknown milestone"):
        publication.check_records()


def test_milestone_headings_are_required_in_order(monkeypatch, tmp_path):
    _, research, record = _tree(monkeypatch, tmp_path)
    _records(record, research)
    _milestones(research)
    page = research / "milestones/ms03.md"
    page.write_text(
        "# MS3 · Test\n\n## Question\n\n## Decision\n\n## Test\n\n"
        "## Observations\n\n## Limits\n\n## Evidence\n"
    )

    with pytest.raises(ValueError, match="exactly"):
        publication.check_milestones()
