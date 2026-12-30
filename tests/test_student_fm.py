"""2.3-11 FM-guided Student: shapes, parameter budgets, fusion, schedules, PCA and pack nesting."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from canfl.student import fm_pack, fm_train
from canfl.student.model import BYTE_PAD, WINDOW, Windows


def fake_windows(n, n_ids=106, seed=0):
    g = torch.Generator().manual_seed(seed)
    dlc = torch.randint(0, 9, (n, WINDOW), generator=g)
    payload = torch.randint(0, 256, (n, WINDOW, 8), generator=g)
    payload = torch.where(torch.arange(8) < dlc[..., None], payload, BYTE_PAD)
    return Windows(
        torch.randint(0, n_ids + 1, (n, WINDOW), generator=g),
        payload,
        dlc,
        torch.rand((n, WINDOW, 2), generator=g),
    )


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_student_sizes_match_registered_parameter_counts():
    assert count(fm_train.FMStudent(106, width=64, layers=2)) == 105_760
    assert count(fm_train.FMStudent(106, width=128, layers=4)) == 598_304
    with_msg = fm_train.FMStudent(106, width=64, layers=2, feat="msg32")
    assert count(with_msg) == 105_760 + 64 * 32 + 32


def test_lstm_budget_is_close_to_small_student():
    lstm = fm_train.NextFrameLSTM(106)
    assert abs(count(lstm) - 105_760) / 105_760 < 0.10


def test_pack_outputs_and_scores_have_expected_shapes():
    x = fake_windows(3)
    for feat, shape in (("msg32", (3, WINDOW, 32)), ("win64", (3, 64))):
        model = fm_train.FMStudent(106, width=64, layers=2, feat=feat)
        score, out = model.pack_outputs(x)
        assert score.shape == (3,) and out.shape == shape
    lstm = fm_train.NextFrameLSTM(106)
    assert lstm.frame_nll(x).shape == (3, WINDOW - 1)
    assert lstm.top5_nll(x).shape == (3,)


def test_per_message_scores_without_features():
    """2.3-19 S1+dense：跟 S1+score 一樣大；窗分數是最高 5 條訊息的平均。"""
    x = fake_windows(3)
    model = fm_train.FMStudent(106, width=128, layers=4, dense=True)
    assert count(model) == 598_304
    score, feat, msg = model.pack_outputs(x, messages=True)
    assert feat is None and msg.shape == (3, WINDOW)
    assert torch.allclose(score, msg.sort(dim=1).values[:, -5:].mean(dim=1))
    assert fm_train.schedule("S1+dense", "T") == fm_train.schedule("S1+score", "T")


def test_explanatory_variants_of_2_3_20():
    """S1+pool：頭跟 S1+dense 一樣，但只學整窗一個分數。main-dense-nofill：不練填空。"""
    assert fm_train.GROUPS["S1+pool"] == fm_train.GROUPS["S1+score"]
    assert "S1+pool" in fm_train.POOLED and "S1+pool" not in fm_train.DENSE
    assert fm_train.schedule("S1+pool", "T") == fm_train.schedule("S1+score", "T")
    assert fm_train.GROUPS["main-dense-nofill"] == fm_train.GROUPS["main-dense"]
    assert {"main-dense-nofill"} <= set(fm_train.NO_LOCAL) & set(fm_train.DENSE)
    last, start, _ = fm_train.schedule("main-dense-nofill", "T")
    assert (last, start) == (fm_train.schedule("main-dense", "T")[0], 1)


def test_pack_subset_keeps_unseen_windows_or_a_random_set_of_the_same_size():
    seen = np.array([1, 1, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)
    assert fm_train.pack_subset(seen, "unseen").tolist() == [2, 4, 8]
    matched = fm_train.pack_subset(seen, "matched")
    assert len(matched) == 3 and len(set(matched.tolist())) == 3
    assert matched.tolist() == sorted(matched.tolist())
    assert matched.tolist() == fm_train.pack_subset(seen, "matched").tolist()  # 固定的種子
    for bad in (np.ones(4), np.zeros(4)):
        with pytest.raises(ValueError):
            fm_train.pack_subset(bad, "unseen")
    with pytest.raises(ValueError):
        fm_train.pack_subset(seen, "other")


def test_fusion_uses_calibration_percentiles():
    cal = {"fill": np.arange(100.0), "head": np.arange(100.0) * 2}
    scores = {"fill": np.array([0.0, 50.0, 200.0]), "head": np.array([150.0, 0.0, -5.0])}
    fused = fm_train.fuse(cal, scores, "max", scale="percentile")
    assert np.allclose(fused, [0.76, 0.51, 1.0])
    mean = fm_train.fuse(cal, scores, "mean", scale="percentile")
    assert np.all(mean <= fused)
    only = fm_train.fuse({"fill": cal["fill"]}, {"fill": scores["fill"]}, scale="percentile")
    assert np.allclose(only, [0.01, 0.51, 1.0])


def test_fusion_default_uses_uncapped_quantile_align():
    cal = {"fill": np.arange(101.0), "head": np.arange(101.0) * 2}
    scores = {"fill": np.array([50.0, 99.0, 200.0]), "head": np.array([100.0, 198.0, 100.0])}
    fused = fm_train.fuse(cal, scores, "max")
    assert np.isclose(fused[0], 0.0) and np.isclose(fused[1], 1.0)
    assert fused[2] > 3.0


def test_schedules_follow_the_registration():
    last, start, steps = fm_train.schedule("main", "J")
    assert (last, start) == (10_557, 1) and steps[0] == 256 and steps[-1] == 10_557
    last, start, steps = fm_train.schedule("main", "T")
    assert (last, start) == (10_557 + 2048, 10_558)
    assert steps[0] == 10_557 and steps[1] == 10_557 + 128 and steps[-1] == last
    last, start, steps = fm_train.schedule("S1", "T")
    assert start is None and last == 10_557 and steps[0] == 879


def test_pca_whitens_leading_components():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5000, 6)) * np.array([5.0, 3.0, 1.0, 0.5, 0.2, 0.1])
    mean, comp, scale, share = fm_pack.fit_pca([x[:2500], x[2500:]], 2)
    z = fm_pack.project(x, mean, comp, scale)
    assert z.shape == (5000, 2)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.05)
    assert 0.9 < share < 1.0


def test_label_free_packs_nest_inside_one_permutation():
    names = (
        ["ambient_a"] * 6000 + ["fuzzing_attack_1"] * 3000 + ["accelerator_attack_drive_1"] * 3000
    )
    table = np.zeros(len(names), dtype=[("part", "U8")])
    table["part"] = "public"
    context = SimpleNamespace(table=table, recordings=np.array(names))
    order = fm_pack.public_order(context)
    full = fm_pack.select(context, order)
    held = fm_pack.select(context, order, "fuzzing")
    assert len(full) == len(held) == fm_pack.PACK_SIZE
    recordings = context.recordings
    assert not np.char.startswith(recordings[held], "fuzzing").any()
    kept = full[~np.char.startswith(recordings[full], "fuzzing")]
    assert np.isin(kept, held).all()


def test_cars_partition_local_windows_and_split_by_time():
    from canfl.student import fm_fl

    n = 20
    table = np.zeros(n, dtype=[("seg", "i8"), ("start", "i8")])
    table["seg"] = np.repeat([0, 1], 10)
    table["start"] = np.tile(np.arange(10), 2)[::-1]
    names = np.array(["hwy"] * 12 + ["dyno"] * 8)
    context = SimpleNamespace(table=table, recordings=names)
    uids = np.arange(n)
    cars = fm_fl.car_indices(context, uids, {"a": ["hwy:A"], "b": ["hwy:B"], "c": ["dyno"]})
    assert sorted(np.concatenate(list(cars.values())).tolist()) == list(range(n))
    assert len(cars["a"]) == len(cars["b"]) == 6
    key = table["seg"] * 1000 + table["start"]
    assert key[cars["a"]].max() < key[cars["b"]].min()


def test_fedavg_weights_by_window_count():
    from canfl.student import fm_fl

    states = [{"w": torch.tensor([0.0, 0.0])}, {"w": torch.tensor([4.0, 8.0])}]
    out = fm_fl.average(states, [3, 1])
    assert torch.allclose(out["w"], torch.tensor([1.0, 2.0]))
