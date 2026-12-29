import hashlib
import json
from unittest.mock import patch

import pytest

from scripts import ms8_feedback as f


@pytest.mark.parametrize("arm,n", [("stock", 17), ("copied64", 13)])
def test_original(arm, n, tmp_path):
    old = f.parent(arm)
    assert sum(r["first"]["public"] != "pass" for r in old["records"]) == n
    path = tmp_path / "broken"
    path.write_text("{}")
    with pytest.raises(ValueError, match="first stream"):
        f.prepare(arm, path)
    with pytest.raises(ValueError, match="first answer"):
        f.prompts(arm, "blind", ["wrong"] * n)


@pytest.mark.parametrize("mode", f.MODES)
def test_replay(mode, tmp_path):
    old = f.parent("stock")
    rows = old["records"]
    pairs = f.gen.panel()
    lines = ["{}"]
    for i, r in enumerate(rows):
        r["first"]["sha256"] = f.gen.repair.digest(str(i))
        lines.append(json.dumps({"first": {"text": str(i)}}))
    p = tmp_path / "first"
    p.write_text("\n".join(lines + ["{}"]))
    old["private_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    def fresh(*_):
        return json.loads(json.dumps(old))

    with patch.object(f, "parent", fresh):
        a = f.prepare("stock", p)
        with pytest.raises(ValueError):
            f.prompts("stock", mode, a + ["x"])
        with f.revision("stock", mode, a):
            assert len(f.gen.panel()) == 17
            head = old["header"]
            foot = {"elapsed_s": 2, "peak_bytes": head["resident_bytes"]}
            raw = [head]
            for c, s in f.gen.panel():
                m = f.gen.repair.messages(c, s)
                assert len(m) == 3 and c.hidden.strip() not in m[-1]["content"]
                assert (c.public.strip() in m[-1]["content"]) == (mode == "informed")
                raw.append(
                    dict(
                        **f.gen._identity(c, s),
                        first={"tokens": 2, "text": "bad", "eos": True},
                    )
                )
            path = tmp_path / "raw"
            path.write_text("\n".join(map(json.dumps, [*raw, foot])))
        assert f.gen.panel() == pairs
        out = f.receipt("stock", mode, p, path)
        assert out["both"] == old["both"] and len(out["records"]) == 24
        for row in out["records"]:
            assert (row["revision"] is None) == (row["first"]["public"] == "pass")
        with pytest.raises(ValueError, match="identity"):
            f.receipt("stock", "blind" if mode == "informed" else "informed", p, path)
        assert f.gen.panel() == pairs
