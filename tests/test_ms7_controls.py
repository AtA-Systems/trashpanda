import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from scripts import ms7_controls as controls
from trashpanda import checkpoint as cp


def test_weights_and_actions():
    weights = controls.view_weights(3, {"clear": [0], "ambiguous": [2]})
    assert weights.tolist() == [[1, 0, 0, 0], [1, 0.5, 1, 0.5], [1, 0, 0, 0]]
    model = controls.Scalar()
    with torch.no_grad():
        model.action.copy_(torch.tensor([3.0, -1.0]))
    x = torch.zeros(2, 5, 16)
    x[:, 0] = 1
    assert (model.logits(x[:, :1])[:, -1] == 3).all()
    assert (model.logits(x)[:, -1] == -1).all()
    assert model.logits(x)[:, 1:5].isneginf().all()


def test_calibration_keeps_first_best_and_counts_wrong_slot():
    scores = torch.tensor([[[2.0, 3.0], [4.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]])
    targets = torch.tensor([[0, 0], [2, 2]])
    assert controls.select_threshold(scores, targets) == (4.0, [1, 2])
    tied = torch.tensor([[[2.0]], [[3.0]]])
    assert controls.select_threshold(tied, torch.tensor([[0], [1]])) == (2.0, [1, 0])
    above, counts = controls.select_threshold(tied, torch.ones(2, 1))
    assert above > 3 and counts == [1, 1]


def test_native_preserves_classifier_and_masks_empty_slots(tmp_path):
    from safetensors.torch import save_file
    from transformers import BertConfig, BertForSequenceClassification

    torch.set_num_threads(1)
    config = BertConfig(
        vocab_size=128,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=1,
    )
    config.to_json_file(tmp_path / "config.json")
    original = BertForSequenceClassification(config).eval()
    save_file(original.state_dict(), tmp_path / "model.safetensors")
    model = controls.native_model(tmp_path, {"local": -5, "returned": 6})
    ids = torch.zeros((1, 5, 8), dtype=torch.int32)
    ids[0, 0, :5] = torch.tensor([101, 2, 102, 3, 102])
    types = torch.zeros_like(ids)
    types[:, :, 3:] = 1
    with torch.inference_mode():
        ref = original(
            ids[:, 0], attention_mask=ids[:, 0].ne(0), token_type_ids=types[:, 0]
        ).logits
        result = model(ids, types, None)
        torch.testing.assert_close(result[:, :1], ref)
        assert result[:, 1:5].isneginf().all()
        assert result[0, -1] == 6
        assert model(ids[:, :1], types[:, :1], None)[0, -1] == -5


def test_synthetic_schedule_saves_best_and_latest(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(controls.train, "HALF", 1)
    monkeypatch.setattr(controls.train, "MAX", 2)
    path = tmp_path / "toy.npz"
    np.savez(
        path,
        q=np.ones((16, 42), np.int32),
        docs=np.ones((1, 214), np.int32),
        refs=np.zeros((16, 4, 5), np.int32),
        x=np.ones((16, 4, 5, 16), np.float32),
        y=np.tile([0, 1, 0, 5], (16, 1)),
    )
    data = controls.train.Data(path, "cpu")
    report = controls.fit_scalar(
        data, data, [0, 3], {"clear": [], "ambiguous": []}, "toy", {}, tmp_path
    )
    assert [v["n"] for v in report["validation"]] == [2, 2]
    assert report["best_step"] == 1
    for kind, step in [("best", 1), ("latest", 2)]:
        model = controls.Scalar()
        opt = torch.optim.AdamW(model.parameters())
        payload = cp.load_checkpoint(
            tmp_path / f"scalar-{kind}.pt", model=model, optimizer=opt
        )
        assert payload["state"]["update_step"] == step
        assert payload["sampler"] == {"seed": 11, "next_step": step + 1}
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0003 * step / 1000)


def test_load_scalar_sdk_and_reject_tampering(tmp_path):
    model = controls.Scalar()
    with torch.no_grad():
        model.action.fill_(100)
    path = tmp_path / "scalar-best.pt"
    tok = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"x": 1}, unk_token="x")).save(str(tok))
    ranker = {"sha256": {tok.name: controls.train.sha(tok)}}
    cp.save_checkpoint(
        path,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        state=cp.TrainingState(0, 0, 0),
        config={},
        sampler_state={},
        tokenizer_snapshot=ranker,
        data_identity="toy",
    )
    report = {
        "ranker": ranker,
        "data_identity": "toy",
        "scalar": {"sha256": {"best": controls.train.sha(path)}},
    }
    (tmp_path / "controls.json").write_text(json.dumps(report))
    policy = controls.load_control("scalar", tmp_path, tmp_path)
    assert policy("x", [(SimpleNamespace(text="x", title="x"), 1.0)], False) == 1
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        controls.load_control("scalar", tmp_path, tmp_path)
