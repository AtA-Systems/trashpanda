import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")
from scripts import converge_ms6_s2 as c

pytestmark = pytest.mark.unit


def test_first_plateau_and_late_breakout():
    trace = [4.0] * 7
    first = c.decision(trace)
    assert first["reduced"] and not first["converged"] and first["lr"] == 0.00015
    assert c.decision(trace + [4.0] * 5)["lr"] == 0.000075
    result = c.decision(trace + [4.0] * 5 + [3.97])
    assert result["reset"] and not result["converged"] and result["stale"] == 0
    assert result["best_step"] == 610 + 12 * 125
    assert c.decision([4.0] * 26)["converged"] is False
    assert c.decision([4.0] * 27)["converged"] is True
    with pytest.raises(ValueError):
        c.decision([4.0] * 28)


def test_floor_patience_stability_and_delayed_gain():
    assert not c.decision([4.0] * 26 + [3.999])["converged"]
    assert not c.decision([4.0] * 21 + [4.01, 4.04] * 3)["converged"]
    assert not c.decision([4.0] * 24 + [4.01] * 3)["converged"]
    assert c.decision([4.0] * 26 + [3.9])["reset"]
    assert not c.decision([4 - 0.01 * i for i in range(40)])["converged"]
    with pytest.raises(ValueError):
        c.decision([4, float("nan")])
    assert c.offset(610) == 0 and c.offset(1221) == 16384 and c.offset(6100) == 0


def test_overlap_and_bounded_slots():
    pool = c.FairSlots(3)
    barrier = threading.Barrier(3, timeout=5)

    def share(_):
        with pool.slot():
            barrier.wait()

    with ThreadPoolExecutor(12) as workers:
        list(workers.map(share, range(12)))
    assert pool.serving == 12 and pool.available == 3


def test_adaptive_resume(tmp_path):
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=c.RATES[0])
    scheduler = c.Schedule([4.0], opt)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024)
    for _ in range(6):
        scheduler.observe(4.0)
    assert opt.param_groups[0]["lr"] == c.RATES[1]
    step = 610 + 6 * 125
    cfg = c.config(c.cp.Run("reader", "en", 11, "fresh", 610), "a" * 64)
    path = tmp_path / "x.pt"
    c.cp.save_checkpoint(
        path,
        model=model,
        optimizer=opt,
        state=c.cp.state_at(step),
        config=cfg,
        sampler_state={"next_byte": c.offset(step)},
        tokenizer_snapshot=c.cp.TOKENIZER,
        data_identity=c.cp.data_id(cfg),
        scheduler=scheduler,
        extra={"scaler": scaler.state_dict()},
    )
    pin = c.cp.sha(path)
    assert c.restore_continuation(path, pin, cfg, 4.0, model, opt, scaler) == [4.0] * 7
    with pytest.raises(ValueError):
        c.restore_continuation(
            path, pin, {**cfg, "parent": "b" * 64}, 4.0, model, opt, scaler
        )
