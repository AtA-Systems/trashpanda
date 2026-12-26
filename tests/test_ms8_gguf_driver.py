import subprocess
from unittest.mock import Mock

import pytest

from scripts import ms8_gguf_driver as d


def test_paths(tmp_path, monkeypatch):
    name = str(tmp_path)
    monkeypatch.setattr(d, "DIRS", (name,))
    with pytest.raises(ValueError):
        d.driver_dirs()
    for lib in ("libnvidia-ml.so.1", "libcuda.so.1"):
        (tmp_path / lib).touch()
    with pytest.raises(ValueError):
        d.driver_dirs()
    monkeypatch.setattr(d, "trusted", lambda _: None)
    assert d.driver_dirs() == name
    assert d.g.nonempty_paths("bin", name) == "bin:" + name
    assert d.g.nonempty_paths("bin", None) == "bin"


@pytest.mark.parametrize("code", [0, 12, 9])
def test_driver(monkeypatch, code):
    device = {"uuid": "same"}
    monkeypatch.setattr(d.g, "BASE_ENV", {})
    mock = Mock(
        side_effect=[
            subprocess.CalledProcessError(code, "query") if code else device,
            device,
        ]
    )
    monkeypatch.setattr(d.g, "gpu", mock)
    monkeypatch.setattr(d, "driver_dirs", lambda: "/driver")
    if code == 9:
        with pytest.raises(subprocess.CalledProcessError):
            d.probe()
        assert mock.call_count == 1
    else:
        d.probe()
        assert mock.call_count == 2 and d.g.BASE_ENV == {"LD_LIBRARY_PATH": "/driver"}
