import json
from pathlib import Path

import pytest
import torch

from scripts import train_ms7 as train
from scripts import verify_ms7 as v

pytestmark = pytest.mark.unit


def setup():
    return [
        {
            "tag": "setup",
            "hardware": "Tesla T4",
            "memory": 16 * 1024**3,
            "torch": "test",
            "cuda": "test",
            "python": "test",
            "data": v.digest(v.RECEIPT),
            "runner": v.digest(v.RUNNER),
            "wiki_core": v.digest(Path(v.wiki_core.__file__)),
        },
        {"tag": "restored", "step": 16, "validation_and_save_seconds": 0.75},
    ]


def evaluation(name, step, weak=False):
    n = 1800 if weak else 128
    labels = [s * n for s in ("00", "01", "04", "05")]
    event = {
        "name": name,
        "step": step,
        "targets": labels,
        "predictions": labels.copy(),
        "n": n,
        "correct": [n] * 4,
    }
    if weak:
        return dict(event, tag="weak")
    return dict(
        event,
        tag="validation",
        loss=0.25,
        sha256="a" * 64,
        best_step=1250,
        stopped=step >= 6250,
    )


def history(rounds):
    events = setup()
    for step in [64, *range(250, rounds * 1250 + 1, 250)]:
        events.append(
            {
                "tag": "progress",
                "step": step,
                "active": list(train.RUNS),
                "seconds": 1.0,
                "remaining": 5000.0,
                "reserved": 200,
            }
        )
        if step % 1250 == 0:
            events.extend(evaluation(name, step) for name in train.RUNS)
    return events


def end(reason, latest):
    return {
        "tag": "end",
        "reason": reason,
        "latest": latest,
        "best": {k: min(s, 1250) for k, s in latest.items()},
        "peak": 100,
        "reserved": 200,
    }


def test_probe_duration():
    events = setup()
    assert v.replay(events)["reason"] == "partial"
    events[1]["validation_and_save_seconds"] = float("inf")
    with pytest.raises(ValueError, match="probe duration"):
        v.replay(events)


def test_ties_stop_and_weak_prefix():
    events = history(5)
    events.extend(
        [
            evaluation("pre11", 1250, True),
            end("complete", dict.fromkeys(train.RUNS, 6250)),
        ]
    )
    result = v.replay(events)
    assert result["best"] == dict.fromkeys(train.RUNS, 1250)
    assert result["weak"] == {"pre11": [1800] * 4}
    events[-3]["stopped"] = False
    with pytest.raises(ValueError, match="stop decision"):
        v.replay(events)


def test_budget_mid_round_and_incomplete_history():
    events = history(2)[:-2]
    assert v.replay(events)["reason"] == "partial"
    events.append(end("budget", {"pre11": 2500, "scratch11": 1250, "scratch23": 1250}))
    assert v.replay(events)["reason"] == "budget"
    events[-1]["reason"] = "complete"
    with pytest.raises(ValueError, match="end reason"):
        v.replay(events)
    events.pop()
    events[-1]["best_step"] = 2500
    with pytest.raises(ValueError, match="earliest best"):
        v.replay(events)


@pytest.mark.parametrize(
    "field,value",
    [
        ("predictions", ["02" * 128] * 4),
        ("correct", [128] * 3 + [127]),
        ("targets", ["00" * 128] * 4),
        ("n", 1800),
        ("loss", float("nan")),
        ("name", "pre11"),
        ("sha256", "bad"),
    ],
)
def test_invalid_validation(field, value):
    events = history(1)
    events[-1][field] = value
    with pytest.raises(ValueError):
        v.replay(events)


def test_missing_progress_or_changed_targets():
    events = history(1)
    with pytest.raises(ValueError, match="order"):
        v.replay(events[:3] + events[4:])
    events[-1]["predictions"][2] = events[-1]["targets"][2] = "03" * 128
    with pytest.raises(ValueError, match="changed targets"):
        v.replay(events)


def write_events(root, events):
    (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_cli_empty_budget(tmp_path, monkeypatch, capsys):
    write_events(tmp_path, [setup()[0], end("budget", dict.fromkeys(train.RUNS, 0))])
    monkeypatch.setattr("sys.argv", ["verify_ms7", str(tmp_path)])
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    v.main()
    assert json.loads(capsys.readouterr().out)["reason"] == "budget"


def test_full_sdk_checkpoint(tmp_path, monkeypatch):
    # Synthesize the runner's saved state without an update, CUDA or corpus.
    events = history(1)[:-2]
    step = 1250
    lane = object.__new__(train.Fit)
    lane.name, lane.seed, lane.root = "pre11", 11, tmp_path
    lane.model = train.WikiCore()
    lane.identity = events[0]["data"]
    lane.ranker = json.loads(v.RANKER.read_bytes())
    lane.tokens, lane.best, lane.best_step = 1000 * step, 512, step
    lane.opt = train.optimizer(lane.model, True, False)
    for group in lane.opt.param_groups:
        group["fused"] = True
        group["lr"] = group["peak"] * train.lr_factor(step)
        for param in group["params"]:
            lane.opt.state[param] = {
                "step": torch.tensor(float(step)),
                "exp_avg": torch.zeros(()).expand_as(param),
                "exp_avg_sq": torch.zeros(()).expand_as(param),
            }
    lane.scaler = torch.amp.GradScaler("cpu", init_scale=32, growth_interval=1000000)
    lane.scaler.load_state_dict(dict(lane.scaler.state_dict(), _growth_tracker=step))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rng = train.cp.capture_rng_state()
    rng["cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    monkeypatch.setattr(train.cp, "capture_rng_state", lambda: rng)
    path = lane.save(step)
    events[-1]["sha256"] = v.digest(path)
    write_events(tmp_path, events)
    result = v.verify(tmp_path)
    assert result["histories"]["pre11"][0]["consumed_tokens"] == lane.tokens
    row = result["histories"]["pre11"][0]
    payload = torch.load(path, weights_only=True, map_location="cpu")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    for obj, key, value, message in [
        (payload["optimizer"]["state"][0], "step", torch.tensor(1.0), "optimizer step"),
        (payload["extra"], "best", 511, "extra"),
        (payload["sampler"], "seed", 23, "sampler"),
        (
            payload["model"],
            "action",
            torch.full_like(payload["model"]["action"], float("inf")),
            "nonfinite",
        ),
    ]:
        old, obj[key] = obj[key], value
        with pytest.raises(ValueError, match=message):
            v.checkpoint(path, lane.name, row, events[0], lane.ranker)
        obj[key] = old
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        v.verify(tmp_path)
