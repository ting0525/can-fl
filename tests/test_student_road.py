import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from canfl.student import data, experiment
from canfl.student.experiment import train
from canfl.student.model import Student, random_mask


@pytest.fixture
def raw():
    shape = (1248, 128)
    return {
        "window_uid": np.arange(shape[0]),
        "ts": np.zeros(shape),
        "can_id": np.full(shape, 100),
        "dlc": np.full(shape, 2),
        "data": np.ones((*shape, 8), dtype=np.uint8),
        "gap_ms": np.full(shape, 12.0),
    }


def test_vocab_padding_mask_and_scoring(raw):
    small = {key: value[:2] for key, value in raw.items()}
    small["can_id"][0, 0] = 999
    small["gap_ms"][0, 0] = np.nan
    batch = data.encode(small, np.array([100]))
    assert batch.ids[0, 0] == 0
    assert batch.ids[0, 1] == 1
    assert (batch.payload[..., 2:] == 256).all()
    assert batch.timing[0, 0].tolist() == [0.0, 0.0]
    assert batch.timing[0, 1, 1] == 1
    model = Student(1).eval()
    mask = random_mask(2, torch.Generator().manual_seed(14), torch.device("cpu"))
    assert mask.sum(dim=1).tolist() == [19, 19]
    assert model.masked_nll(batch, mask).shape == (38,)
    assert torch.isfinite(model.top5_nll(batch)).all()
    # A masked frame's raw feature values do not change the encoder output.
    altered = batch._replace(ids=torch.where(mask, 0, batch.ids))
    torch.testing.assert_close(model.features(batch, mask), model.features(altered, mask))


def test_read_group_permissions_and_alignment(tmp_path, raw):
    with pytest.raises(ValueError, match="local-only"):
        data.load_public("A", tmp_path, [100])
    (tmp_path / "manifest.json").write_text(
        json.dumps({"kind": "mixed", "teacher_sha256": data.TEACHER_SHA256})
    )
    np.savez(tmp_path / "windows.npz", **raw)
    vocab = np.array([100])
    _, targets, _ = data.load_public("A-prime", tmp_path, vocab)
    assert targets is None
    with pytest.raises(FileNotFoundError, match="teacher_scores"):
        data.load_public("B", tmp_path, vocab)
    with pytest.raises(FileNotFoundError, match="labels"):
        data.load_public("C", tmp_path, vocab)
    np.savez(
        tmp_path / "teacher_scores.npz",
        window_uid=raw["window_uid"][::-1],
        score_top5=np.linspace(0, 2, 1248),
        teacher_seen=np.zeros(1248, bool),
    )
    with pytest.raises(AssertionError):
        data.load_public("B", tmp_path, vocab)


@pytest.mark.parametrize(
    ("group", "expected"),
    (
        ("A", {"local_mlm"}),
        ("A-prime", {"local_mlm", "public_mlm"}),
        ("A-prime-normal", {"local_mlm", "public_mlm"}),
        ("B", {"local_mlm", "public_mlm", "teacher_mse"}),
        ("C", {"local_mlm", "public_mlm", "label_bce"}),
        ("E", {"local_mlm", "public_mlm", "teacher_mse"}),
    ),
)
def test_each_training_group_uses_only_its_registered_losses(tmp_path, raw, group, expected):
    shared = tmp_path / "shared"
    shared.mkdir()
    np.savez(shared / "local.npz", **{key: val[:64] for key, val in raw.items()})
    kind = data.GROUP_PACK_KIND[group]
    pack = None
    if kind is not None:
        pack = tmp_path / kind
        pack.mkdir()
        manifest = {
            "kind": kind,
            "teacher_sha256": data.TEACHER_SHA256,
            "window_table_hash": "test-fixture",
            "held_family": None,
        }
        (pack / "manifest.json").write_text(json.dumps(manifest))
        ids = raw["window_uid"]
        np.savez(pack / "windows.npz", **raw)
        if group in ("B", "E"):
            np.savez(
                pack / "teacher_scores.npz",
                window_uid=ids,
                score_top5=np.linspace(0, 2, len(ids), dtype=np.float32),
                teacher_seen=np.ones(len(ids), dtype=bool),
            )
        elif group == "C":
            np.savez(
                pack / "labels.npz",
                window_uid=ids,
                is_attack=(ids % 2 == 0),
                family=np.repeat("fixture", len(ids)),
                recording_group=np.repeat("fixture", len(ids)),
            )
    args = SimpleNamespace(
        group=group, seed=0, pack=pack, shared=shared, out=tmp_path / "out", smoke=True
    )
    config = {"id_vocab": [100], "window_table_hash": "test-fixture"}
    train(args, config, torch.device("cpu"))
    result = json.loads((args.out / "metrics.json").read_text())
    assert len(result["loss"]) == 2
    assert all(set(step) == {"step", *expected} for step in result["loss"])
    assert result["development"] == {}


def test_formal_shard_validates_before_scoring_and_reserves_once(tmp_path, monkeypatch):
    commit = "a" * 40
    test_ids = np.array([0, 1, 2, 3])
    cal_ids = np.array([4, 5])
    y = np.array([0, 0, 1, 1])
    stage = tmp_path / "test"
    trained = tmp_path / "train"
    trained.mkdir()
    config_path = trained / "config.json"
    config_path.write_text(json.dumps({"group": "B", "smoke": False}))
    weights = trained / "step-156.pt"
    torch.save(Student(1).state_dict(), weights)
    entry = {
        "name": "all-B-s0",
        "step": 156,
        "run_path": str(trained),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "stage": 4,
                "commit": commit,
                "window_table_hash": "fixture",
                "result_root": str(stage),
                "shard_count": 3,
                "runs": [entry],
            }
        )
    )
    teacher = tmp_path / "teacher.npz"
    np.savez(
        teacher,
        teacher_sha256=data.TEACHER_SHA256,
        window_uid=test_ids,
        labels=y,
        score_top5=np.array([0.5, 1.5, 0.9, 2.9]),
    )
    args = SimpleNamespace(
        lock=lock,
        teacher_scores=teacher,
        out=stage,
        shared=tmp_path,
        shard_index=0,
        shard_count=3,
    )
    defaults = {
        "window_table_hash": "fixture",
        "test_uid_sha256": data.uid_digest(test_ids),
        "id_vocab": [100],
    }
    loaded = []
    context = SimpleNamespace(
        hash="fixture",
        test=test_ids,
        calibration=cal_ids,
        table={"label": y},
        raw=lambda indices: "abstract-test-frames",
    )

    def load():
        loaded.append("loaded")
        return context

    monkeypatch.setattr(experiment.run, "commit", lambda: commit)
    monkeypatch.setattr(data.RoadWindows, "load", load)
    monkeypatch.setattr(data, "encode", lambda raw, vocab: raw)
    monkeypatch.setattr(
        experiment,
        "load_eval",
        lambda path, vocab: ("abstract-cal-frames", np.array([0, 0]), cal_ids[::-1]),
    )
    original = config_path.read_bytes()
    config_path.write_text(json.dumps({"group": "C", "smoke": False}))
    with pytest.raises(ValueError, match="Frozen configuration mismatch"):
        experiment.formal_evaluate(args, defaults, torch.device("cpu"))
    assert loaded == [] and not stage.exists()
    config_path.write_bytes(original)
    with pytest.raises(ValueError, match="registered normal windows"):
        experiment.formal_evaluate(args, defaults, torch.device("cpu"))
    assert not stage.exists()
    monkeypatch.setattr(
        experiment,
        "load_eval",
        lambda path, vocab: ("abstract-cal-frames", np.array([0, 0]), cal_ids),
    )
    scored = []

    def predict(model, windows, device, group):
        scored.append(windows)
        score = np.array([1.0, 2.0] if windows == "abstract-cal-frames" else [0.5, 1.5, 0.9, 2.9])
        return {"common": score, "deployment": score}

    monkeypatch.setattr(experiment, "predict", predict)
    experiment.formal_evaluate(args, defaults, torch.device("cpu"))
    assert scored == ["abstract-test-frames", "abstract-cal-frames"]
    result = json.loads((stage / "shard-0-of-3" / "all-B-s0.json").read_text())
    assert result["deployment"]["q99"] == pytest.approx(1.99)
    assert result["deployment"]["tpr"] == 0.5
    assert result["deployment"]["fpr"] == 0
    with pytest.raises(FileExistsError, match="already reserved"):
        experiment.formal_evaluate(args, defaults, torch.device("cpu"))
    assert len(scored) == 2
