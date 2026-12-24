"""Fast public checks; no download, model load or scoring."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest

from scripts import verify_ms7_eval

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["01_train_wiki_core", "02_wiki_assistant"])
def test_clean_executable_cells(name):
    notebook = json.loads((ROOT / "examples" / f"{name}.ipynb").read_bytes())
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert len({c["id"] for c in cells}) == len(cells)
    for cell in cells:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec")


def test_git_setup_reuses_pinned_checkout_and_preserves_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    source = tmp_path / "origin"
    marker = Path("src/trashpanda/cognition/wiki_core.py")
    (source / marker).parent.mkdir(parents=True)
    (source / marker).touch()
    git = ["git", "-C", str(source)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", str(marker)], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    rev = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    cells = [
        json.loads(p.read_bytes())["cells"][1]
        for p in sorted((ROOT / "examples").glob("0*_wiki*.ipynb"))
    ]
    assert len(cells) == 2 and cells[0]["source"] == cells[1]["source"]
    setup = (
        "".join(cells[0]["source"])
        .replace("/content", str(tmp_path))
        .replace("https://github.com/AtA-Systems/trashpanda.git", source.as_uri())
        .replace("74b3013a5d95eacb91fd97f6d973bd9ca9831608", rev)
    )
    script = tmp_path / "setup.py"
    script.write_text(setup)
    runpy.run_path(str(script))
    source.rename(tmp_path / "offline")
    local = runpy.run_path(str(script))["ROOT"] / marker
    local.write_text("user edits")
    with pytest.raises(RuntimeError, match="local edits"):
        runpy.run_path(str(script))
    assert local.read_text() == "user edits"


def test_demo_does_not_reuse_assessment_articles():
    demo = json.loads((ROOT / "examples/wiki-demo-sources.json").read_bytes())
    panel = json.loads(verify_ms7_eval.PANEL.read_bytes())
    assert len(demo["sources"]) == 7
    assert not {d["entity"] for d in demo["sources"].values()} & {
        d["entity"] for d in panel["sources"].values()
    }
    assert demo["sha256"] == panel["sha256"]


def test_hub_release_matches_training_inputs():
    reports = ROOT / "reports/cognition"
    pins = json.loads((reports / "COG-EXP-021-hub.json").read_bytes())
    prepared = json.loads((reports / "COG-EXP-021-prepare.json").read_bytes())
    for part in ("train", "dev"):
        assert (
            pins["views"][part + ".npz"]["sha256"]
            == prepared[part + "-stats"]["sha256"]
        )
    assert set(pins["weights"]) == {
        f"weights/{arm}.safetensors" for arm in ("pre11", "scratch11", "scratch23")
    }
    for kind in ("model", "dataset"):
        revision = pins[kind]["revision"]
        assert len(revision) == 40 and int(revision, 16)
        assert revision in (ROOT / "docs/research/reproduce.md").read_text()


def test_replay_public_assessment(monkeypatch):
    monkeypatch.setattr("sys.argv", ["verify_ms7_eval"])
    verify_ms7_eval.main()
