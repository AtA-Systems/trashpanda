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


def test_regional_model_redirect(capsys):
    from urllib.request import Request

    g = d.g

    def redirect(url, source=g.MODEL.url):
        return g.Redirects().redirect_request(Request(source), None, 302, "", {}, url)

    good = "https://example.gcp.cdn.hf.co/blob?secret=test"
    assert redirect(good).full_url == good
    for url in (
        "http://example.cdn.hf.co/x",
        "https://example.cdn.hf.co.invalid/x",
        "https://user@example.cdn.hf.co/x",
        "https://example.cdn.hf.co:8443/x",
        "https://other.hf.co/x",
    ):
        with pytest.raises(ValueError):
            redirect(url)
    with pytest.raises(ValueError):
        redirect(good, g.RUNTIME[0].url)
    assert "secret" not in capsys.readouterr().err


def test_direct():
    g = d.g
    ids = list(g.DIRECT_IDS)

    def call(route, body):
        assert route == "/tokenize"
        if body["content"] == "<|endoftext|>":
            return {"tokens": [151643]}
        assert (
            body["content"]
            == f"<|im_start|>user\n{g.SMOKE}<|im_end|>\n<|im_start|>assistant\n"
        )
        return {"tokens": ids.copy()}

    assert g.fixed_prompt(call, g.SMOKE, 16, direct=True)["prompt"] == ids
    with pytest.raises(ValueError):
        g.fixed_prompt(call, "different", 16, direct=True)
    for i in range(len(ids)):
        ids[i] += 1
        with pytest.raises(ValueError):
            g.fixed_prompt(call, g.SMOKE, 16, direct=True)
        ids[i] -= 1
