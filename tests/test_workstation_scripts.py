"""The workstation scripts parse, and the fan controller runs in its fake mode."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent.parent / "scripts"


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("name", ["tp-run.sh", "tp-bench.sh"])
def test_shell_scripts_parse(name):
    subprocess.run(["bash", "-n", str(HERE / name)], check=True)


def test_fan_controller_dry_run(tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "tp-fans.py"), "--fake", "--dry-run", "--duration", "2",
                          "--interval", "0.5", "--status-every", "1"],
                         env={"TP_FANS_STATE": str(tmp_path / "state.json"), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert "blowers" in out.stdout and "back to automatic" in out.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_tp_run_cogcore_plan_pins_apache_repos(tmp_path):
    import json
    source = tmp_path / "runs" / "apache-110m" / "apache-source"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps({"org": "apache", "seed": 1, "requested_repos": 300, "license": "asf", "repos": []}))
    env = {"PATH": "/usr/bin:/bin", "TP_RUNS": str(tmp_path / "runs"), "TP_DATASETS": str(tmp_path / "datasets"),
           "TP_REPO": str(HERE.parent), "HF_HOME": str(tmp_path / "hf")}
    out = subprocess.run(["bash", str(HERE / "tp-run.sh"), "--size", "cogcore", "--data", "apache", "--apache-from", str(source),
                          "--gpus", "2", "--runner", "venv", "--name", "probe", "--dry-run"],
                         env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "recipe cognitive-core-titanx" in out.stdout
    assert "apache: 300 repos (seed 1), pinned to " + str(source) in out.stdout
    assert str(tmp_path / "datasets" / "apache-300-s1-mistral-c2048") in out.stdout  # 2048-token rows get their own dataset


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_tp_run_keeps_512_dataset_names(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "TP_RUNS": str(tmp_path / "runs"), "TP_DATASETS": str(tmp_path / "datasets"),
           "TP_REPO": str(HERE.parent), "HF_HOME": str(tmp_path / "hf")}
    out = subprocess.run(["bash", str(HERE / "tp-run.sh"), "--size", "110m", "--data", "apache", "--apache-repos", "300",
                          "--gpus", "2", "--runner", "venv", "--name", "probe", "--dry-run"],
                         env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert str(tmp_path / "datasets" / "apache-300-s1-mistral") + " " in out.stdout  # unchanged: existing shards still found
