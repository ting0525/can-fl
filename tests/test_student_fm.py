"""2.3-11 FM-guided Student: shapes, parameter budgets, fusion, schedules, PCA and pack nesting."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from canfl.student import data, fm_pack, fm_train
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


def test_score_only_dense_without_filling_of_2_3_21():
    """S1+dense-nofill：跟 S1+dense 學一樣的東西，步數和存檔跟 main-dense-nofill 一樣。"""
    group = "S1+dense-nofill"
    assert fm_train.GROUPS[group] == fm_train.GROUPS["S1+dense"]
    assert group in fm_train.NO_LOCAL and group in fm_train.DENSE
    assert group not in fm_train.POOLED + fm_train.PACK_FILL
    last, start, steps = fm_train.schedule(group, "T")
    assert (last, start, steps) == fm_train.schedule("main-dense-nofill", "T")
    assert (last, start) == (12_605, 1) and steps[:2] == [256, 512] and steps[-1] == last


@pytest.mark.parametrize(("how", "kept", "total"), [("attack5", 355, 7104), ("attack1", 68, 6817)])
def test_attack_subset_of_the_registered_pack(how, kept, total):
    """正式的知識包：正常 6,749 窗、攻擊 1,443 窗。"""
    is_attack = np.zeros(8192, dtype=bool)
    is_attack[np.random.default_rng(0).choice(8192, 1443, replace=False)] = True
    share = fm_train.ATTACK_SHARES[how]
    keep = fm_train.attack_subset(is_attack, share)
    assert len(keep) == total and is_attack[keep].sum() == kept
    assert is_attack[keep].mean() == pytest.approx(share, abs=1e-4)
    assert np.array_equal(keep, np.unique(keep))  # 排好、沒有重複
    assert np.isin(np.flatnonzero(~is_attack), keep).all()  # 正常窗全留
    assert np.array_equal(keep, fm_train.attack_subset(is_attack, share))  # 固定的種子
    picked = np.random.default_rng(2315).choice(np.flatnonzero(is_attack), kept, replace=False)
    assert np.array_equal(keep[is_attack[keep]], np.sort(picked))


def test_attack_subset_needs_enough_windows_of_both_kinds():
    for bad in (np.zeros(100), np.ones(100), np.repeat([0, 1], [100, 4]), np.repeat([0, 1], 9)):
        with pytest.raises(ValueError):  # 沒有攻擊、沒有正常窗、攻擊不夠抽、算出來是 0 窗
            fm_train.attack_subset(bad, 0.05)


# ---- 用小的假資料試跑 4 步（CPU） ----

PACK_NORMAL, PACK_UNSEEN = 100, 110  # 知識包 130 窗
SUBSET_FIELDS = ("pack_subset", "pack_windows", "pack_attack_windows", "pack_attack_families")


def raw_windows(rng, n, first):
    shape = (n, WINDOW)
    return {
        "window_uid": np.arange(first, first + n),
        "ts": np.zeros(shape),
        "can_id": rng.integers(100, 103, shape),
        "dlc": np.full(shape, 2),
        "data": rng.integers(0, 256, (*shape, 8), dtype=np.uint8),
        "gap_ms": rng.random(shape),
    }


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("study"), np.random.default_rng(0)
    shared, pack = root / "shared", root / "pack"
    shared.mkdir()
    pack.mkdir()
    local, windows = raw_windows(rng, 70, 0), raw_windows(rng, 130, 1000)
    uids = windows["window_uid"]
    np.savez(shared / "local.npz", **local)
    label = np.repeat([0, 1, 6], [20, 5, 5])
    names = np.repeat("fixture", 30)
    np.savez(shared / "dev.npz", **raw_windows(rng, 30, 2000), label=label, recording_group=names)
    cal = {"label": np.zeros(30, dtype=int), "recording_group": names}
    np.savez(root / "calibration.npz", **raw_windows(rng, 30, 3000), **cal)
    manifest = {
        "id_vocab": [100, 101, 102],
        "local_uid_sha256": data.uid_digest(local["window_uid"]),
        "development_dyno": [i < 10 for i in range(30)],
    }
    (shared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    manifest = {"window_uid_sha256": data.uid_digest(uids), "fm_sha256": "fixture"}
    (pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.savez(pack / "windows.npz", **windows)
    seen = rng.permutation(np.arange(130) >= PACK_UNSEEN)
    top5 = rng.normal(3, 2, 130).astype(np.float32)
    np.savez(pack / "fm_scores.npz", window_uid=uids, score_top5=top5, teacher_seen=seen)
    nll = rng.normal(3, 2, (130, WINDOW)).astype(np.float32)
    np.savez(pack / "fm_msg_nll.npz", window_uid=uids, msg_nll=nll)
    attack = rng.permutation(np.arange(130) >= PACK_NORMAL)
    text = np.repeat("fixture", 130)
    family = np.where(attack, rng.choice(["fuzzing", "accelerator"], 130), "normal")
    np.savez(
        pack / "labels.npz", window_uid=uids, is_attack=attack, family=family, recording_group=text
    )
    return SimpleNamespace(
        root=root,
        shared=shared,
        pack=pack,
        seen=seen,
        attack=attack,
        family=family,
        answers={"fm_score": top5, "fm_score_msg": nll},
        windows=data.encode(windows, np.array([100, 101, 102])),
    )


def registered_windows(study, how, kept):
    """照登記的規則自己算一次該留哪些窗，不用受測的函式。"""
    if how is None:
        return np.arange(130)
    if how == "unseen":
        return np.flatnonzero(study.seen == 0)
    if how == "matched":
        return np.sort(np.random.default_rng(2314).choice(130, kept, replace=False))
    if how == "normal":
        return np.flatnonzero(~study.attack)
    normal, attack = np.flatnonzero(~study.attack), np.flatnonzero(study.attack)
    picked = np.random.default_rng(2315).choice(attack, kept - len(normal), replace=False)
    return np.sort(np.concatenate([normal, picked]))


def options(study, group, out, **changes):
    values = {"group": group, "size": "S", "feat": None, "schedule": "T", "seed": 0}
    values |= {"shared": study.shared, "calibration": study.root / "calibration.npz"}
    values |= {"pack": study.pack, "held_family": None, "shuffle_targets": None}
    values |= {"pack_subset": None, "exclude_dev_recordings": None, "select_scale": "percentile"}
    values |= {"out": out, "device": "cpu", "smoke": True, "score_weight": None}
    return SimpleNamespace(**(values | changes))


@pytest.mark.parametrize(
    ("group", "how", "kept"),
    [
        ("S1+dense", "attack5", 105),
        ("S1+dense", "attack1", 101),
        ("S1+dense", "normal", PACK_NORMAL),
        ("S1+dense", "unseen", PACK_UNSEEN),
        ("S1+dense", "matched", PACK_UNSEEN),
        ("S1+score", "unseen", PACK_UNSEEN),
        ("S1+dense", None, 130),
        ("S1+dense-nofill", None, 130),
    ],
)
def test_trial_training_uses_the_chosen_windows(study, tmp_path, monkeypatch, group, how, kept):
    goals, mse = [], fm_train.F.mse_loss
    seen, outputs = [], fm_train.FMStudent.pack_outputs

    def spy(got, goal):
        goals.append(goal.numpy())
        return mse(got, goal)

    def spy_windows(self, x, messages=False):
        if messages:  # 訓練時才會要每條訊息的分數；打分的時候不會
            seen.append(x)
        return outputs(self, x, messages)

    monkeypatch.setattr(fm_train.F, "mse_loss", spy)
    monkeypatch.setattr(fm_train.FMStudent, "pack_outputs", spy_windows)
    out = tmp_path / "out"
    fm_train.train(options(study, group, out, pack_subset=how))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    found = {k: v for k, v in config.items() if k in SUBSET_FIELDS}
    want = {"pack_subset": how, "pack_windows": kept} if how else {}
    keep = registered_windows(study, how, kept)
    assert len(keep) == kept
    if how == "normal":
        want["pack_attack_windows"] = 0
        assert not study.attack[keep].any() and len(keep) == (~study.attack).sum()
    if how in fm_train.ATTACK_SHARES:
        want["pack_attack_windows"] = kept - PACK_NORMAL
        families = study.family[keep][study.attack[keep]].tolist()
        want["pack_attack_families"] = {k: families.count(k) for k in sorted(set(families))}
        assert list(found["pack_attack_families"]) == sorted(set(families))
    assert found == want
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    fill = group != "S1+dense-nofill"
    target = "fm_score" if group == "S1+score" else "fm_score_msg"
    assert set(metrics["loss"][0]) == {"step", target} | ({"local_mlm"} if fill else set())
    assert set(metrics["selected_components"]) == ({"fill", "head"} if fill else {"head"})
    assert (config["local_fill"], config["dense"]) == (fill, group != "S1+score")
    # 逐窗核對：第 i 個留下的窗是原本的第 keep[i] 窗，配的答案是原始答案的第 keep[i] 列，
    # 用留下來的窗自己的平均和標準差標準化。子集 4 步剛好走完一遍；整包 130 窗只走到 128 窗
    order = torch.randperm(kept, generator=torch.Generator().manual_seed(30)).numpy()
    order = order[: 4 * data.BATCH]
    part = study.answers[target][keep]
    part = (part - part.mean()) / part.std()
    assert np.array_equal(np.concatenate(goals), part[order])
    for i, field in enumerate(Windows._fields):
        got = torch.cat([x[i] for x in seen])
        assert torch.equal(got, study.windows[i][torch.as_tensor(keep[order])]), field


def test_teacher_top_weights_of_2_3_23():
    """登記的 1% 知識包：6,817 窗，最高 341 窗各 3.51845，其他各 0.86739，平均是 1。"""
    rng = np.random.default_rng(0)
    score, uids = rng.normal(size=6817), rng.permutation(6817) + 50
    weights, top = fm_train.teacher_top_weights(score, uids)
    assert weights.dtype == np.float32 and len(top) == 341
    assert np.unique(weights).tolist() == pytest.approx([0.86739, 3.51845], abs=5e-6)
    assert weights.astype(float).mean() == pytest.approx(1.0, abs=1e-6)
    assert weights[top].astype(float).sum() / 6817 == pytest.approx(0.176, abs=1e-6)
    assert set(top.tolist()) == set(np.argsort(-score)[:341].tolist())  # 自己排一次
    # 同分：窗編號小的先進
    score, uids = np.array([1.0, 5.0, 5.0, 5.0] + [0.0] * 36), np.arange(40)[::-1].copy()
    weights, top = fm_train.teacher_top_weights(score, uids)
    assert top.tolist() == [2, 3]  # 40 窗的 5% 是 2 窗；三個同分的，編號 36、37 比 38 小
    for bad_score, bad_uids in (
        ([1.0, np.nan] * 20, np.arange(40)),
        (np.ones(40), np.zeros(40, int)),
        (np.ones(5), np.arange(5)),  # 5% 不到 1 窗
        (np.ones(40), np.arange(39)),
    ):
        with pytest.raises(ValueError):
            fm_train.teacher_top_weights(np.asarray(bad_score), np.asarray(bad_uids))


def test_weighted_score_loss_of_2_3_23(study, tmp_path, monkeypatch):
    """加權的那一次：每窗的誤差乘上自己的權重；別的都跟不加權的一樣。"""
    calls, mse = [], fm_train.F.mse_loss

    def spy(got, goal, reduction="mean"):
        calls.append((got.detach().clone(), goal.clone(), reduction))
        return mse(got, goal, reduction=reduction)

    monkeypatch.setattr(fm_train.F, "mse_loss", spy)
    out = {}
    for name, how in (("plain", None), ("weighted", "teacher-top")):
        calls.clear()
        out[name] = tmp_path / name
        fm_train.train(
            options(study, "S1+dense", out[name], pack_subset="attack1", score_weight=how)
        )
        out[name + "-calls"] = list(calls)
    keep = registered_windows(study, "attack1", 101)
    with np.load(study.pack / "fm_scores.npz") as z:
        score, uids = z["score_top5"][keep], z["window_uid"][keep]
    top = np.argsort(-score.astype(float), kind="stable")[:5]  # 101 窗的 5% 是 5 窗
    weights = np.full(101, 0.824 * 101 / 96, np.float32)
    weights[top] = 0.176 * 101 / 5
    plain = json.loads((out["plain"] / "config.json").read_text(encoding="utf-8"))
    config = json.loads((out["weighted"] / "config.json").read_text(encoding="utf-8"))
    added = {k: v for k, v in config.items() if k not in plain}
    assert added == {
        "score_weight": "teacher-top",
        "score_weight_top_windows": 5,
        "score_weight_values": pytest.approx([0.176 * 101 / 5, 0.824 * 101 / 96]),
        "score_weight_top_uid_sha256": data.uid_digest(np.sort(uids[top])),
    }
    assert {k: config[k] for k in plain} == plain | {"pack": config["pack"]}
    assert all(r == "mean" for _, _, r in out["plain-calls"])
    assert all(r == "none" for _, _, r in out["weighted-calls"])
    # 第一步：兩次的模型、窗、答案都一樣，所以加權的損失算得出來
    order = torch.randperm(101, generator=torch.Generator().manual_seed(30)).numpy()
    got, goal, _ = out["weighted-calls"][0]
    first, plain_goal, _ = out["plain-calls"][0]
    assert torch.equal(goal, plain_goal) and torch.allclose(got, first)
    got, goal, _ = out["weighted-calls"][1]  # 第 2 步才記損失
    assert len(got) == data.BATCH
    batch = torch.as_tensor(weights[order[data.BATCH : 2 * data.BATCH]])
    want = (((got - goal) ** 2).mean(1) * batch).mean()
    logged = json.loads((out["weighted"] / "metrics.json").read_text(encoding="utf-8"))["loss"]
    assert logged[0]["fm_score_msg"] == pytest.approx(float(want), rel=1e-5)


@pytest.mark.parametrize(
    "changes",
    [
        {"group": "S1+dense", "pack_subset": "attack5"},
        {"group": "S1+dense", "pack_subset": None},
        {"group": "S1+score", "pack_subset": "attack1"},
        {"group": "main-dense", "pack_subset": None, "feat": "msg32"},
        {"group": "S1+dense", "pack_subset": "attack1", "held_family": "fuzzing"},
    ],
)
def test_score_weight_is_refused_outside_its_registration(study, tmp_path, changes):
    args = options(study, changes.pop("group"), tmp_path / "out", score_weight="teacher-top")
    vars(args).update(changes)
    with pytest.raises(ValueError, match="score-weight|pack-subset"):
        fm_train.train(args)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("how", ["unseen", "attack5", "normal"])
@pytest.mark.parametrize(
    ("group", "changes"),
    [
        ("main", {"feat": "msg32"}),
        ("main-dense", {"feat": "msg32"}),
        ("S1+feat", {"feat": "msg32"}),
        ("S1+pool", {}),
        ("C", {}),
        ("S1", {}),
        ("score-only", {}),
        ("S1+dense-nofill", {}),
        ("S1+score", {"shuffle_targets": 2313}),
        ("S1+dense", {"shuffle_targets": 2313}),
    ],
)
def test_pack_subset_is_refused_for_other_groups(study, tmp_path, how, group, changes):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="pack-subset"):
        fm_train.train(options(study, group, out, pack_subset=how, **changes))
    assert not out.exists()


@pytest.mark.parametrize(
    ("how", "file"), [("unseen", "fm_scores"), ("attack5", "labels"), ("normal", "labels")]
)
def test_pack_subset_needs_matching_window_uids(study, tmp_path, how, file):
    with np.load(study.pack / f"{file}.npz") as z:
        values = dict(z)
    uids = values["window_uid"]
    np.savez(tmp_path / f"{file}.npz", **(values | {"window_uid": uids[::-1]}))
    fm_train.choose_windows(study.pack, uids, how)
    with pytest.raises(AssertionError):
        fm_train.choose_windows(tmp_path, uids, how)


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


# ---- 2.3-24 ----

OLD_FIELDS = [  # 2.3-24 以前，沒有用選項的組在 config.json 裡的欄位和順序
    *("group", "size", "feat", "schedule", "seed", "smoke", "commit", "gpu", "parameters"),
    *("pack", "pack_uid_sha256", "pack_fm_sha256", "held_family", "shuffle_targets_seed"),
    *("local_fill", "pack_fill", "dense", "select_scale", "exclude_dev_recordings"),
    *("local_uid_sha256", "steps", "score_from_step", "checkpoints", "loss_weights", "optimizer"),
    *("seeds", "calibration_seed", "local_windows", "local_batches_per_pass"),
]
REFILL_FIELDS = [
    *("pack_refill", "pack_refill_pack_uid_sha256", "pack_refill_windows"),
    *("pack_refill_uid_sha256", "pack_removed_uid_sha256", "pack_windows", "pack_used_uid_sha256"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# 2.3-24 以前的訓練程式，原封不動。留一份在這裡：提交以後 ``HEAD`` 就是新的了
FROZEN = Path(__file__).parent / "frozen_2_3_24/fm_train.py"
FROZEN_SHA = "030270effdd634fad9a13086efa4593f4f7bdb3f64e219d9008ad666b12f67cf"


@pytest.fixture(scope="module")
def before():
    text = FROZEN.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == FROZEN_SHA
    spec = importlib.util.spec_from_file_location("fm_train_before_2_3_24", FROZEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not hasattr(module, "REFILL_WINDOWS") and "S1-long" not in module.GROUPS
    return module


def run_files(folder):
    """一次訓練寫出來的每一個檔的內容；每次都不同的兩個時間不算。"""
    out = {}
    for path in sorted(folder.iterdir()):
        if path.suffix == ".pt":
            out[path.name] = torch.load(path, weights_only=True)
        elif path.suffix == ".npz":
            with np.load(path) as z:
                out[path.name] = {k: torch.as_tensor(z[k]) for k in z.files}
        else:
            out[path.name] = path.read_text(encoding="utf-8")
    metrics = json.loads(out["metrics.json"])
    del metrics["seconds"], metrics["cpu_ms_per_window"]
    return out | {"metrics.json": metrics}


OLD_GROUPS = [
    *((g, {}) for g in ("S1", "S1+score", "S1+dense", "S1+dense-nofill", "S1+pool", "C")),
    *((g, {}) for g in ("score-only", "LSTM")),
    ("S1", {"schedule": "J"}),
    ("S1+dense", {"held_family": "fuzzing"}),
    ("S1+dense", {"shuffle_targets": 2313}),
    ("S1+dense", {"pack_subset": "attack5"}),
    ("S1+dense", {"pack_subset": "normal"}),
    ("S1+dense", {"pack_subset": "attack1", "score_weight": "teacher-top"}),
]


@pytest.mark.parametrize(("group", "more"), OLD_GROUPS)
def test_old_groups_are_identical_to_the_version_before(study, before, tmp_path, group, more):
    """舊的組不給新選項：跟 2.3-24 以前的程式各練一次，寫出來的每一個檔都一模一樣。"""
    torch.set_num_threads(2)  # 訓練結束時會改成 2；第一次就用 2，兩次才會一模一樣
    args = options(study, group, tmp_path / "before", **more)
    assert not {"fill_source", "public_windows", "pack_refill"} & set(vars(args))
    before.train(args)
    fm_train.train(options(study, group, tmp_path / "now", **more))
    # 命令列沒有給新選項的時候，值是 None
    none = {"fill_source": None, "public_windows": None, "pack_refill": None}
    fm_train.train(options(study, group, tmp_path / "none", **none, **more))
    old, now, same = (run_files(tmp_path / x) for x in ("before", "now", "none"))
    for new in (now, same):
        assert list(new) == list(old)
        assert new["config.json"] == old["config.json"]  # 欄位、順序、數值，整個檔一樣
        assert new["metrics.json"] == old["metrics.json"]
        for name in (n for n in old if n.endswith((".pt", ".npz"))):
            assert list(new[name]) == list(old[name]), name
            assert all(torch.equal(new[name][k], v) for k, v in old[name].items()), name
    if not more:
        assert list(json.loads(old["config.json"])) == OLD_FIELDS


def test_s1_long_has_the_steps_and_checkpoints_of_schedule_t(study, tmp_path):
    last, start, steps = fm_train.schedule("S1-long", "T")
    assert (last, start) == (12_605, None)
    assert steps == fm_train.schedule("S1+dense", "T")[2] and len(steps) == 17
    assert (steps[0], steps[-1]) == (10_557, 12_605)
    assert fm_train.schedule("S1", "T")[0] == 10_557  # 舊的 S1 不變
    with pytest.raises(ValueError, match="schedule T"):
        fm_train.schedule("S1-long", "J")
    assert fm_train.GROUPS["S1-long"] == fm_train.GROUPS["S1"]
    torch.set_num_threads(2)  # 同上
    for group in ("S1", "S1-long"):
        fm_train.train(options(study, group, tmp_path / group, pack=None))
    long, short = (read(tmp_path / g / "config.json") for g in ("S1-long", "S1"))
    assert long == short | {"group": "S1-long"} and long["pack"] is None
    metrics = read(tmp_path / "S1-long/metrics.json")
    assert set(metrics["loss"][-1]) == {"step", "local_mlm"}
    assert set(metrics["selected_components"]) == {"fill"}
    # 同樣的步數裡，練的東西跟 S1 一模一樣
    a, b = (torch.load(tmp_path / g / "step-4.pt", weights_only=True) for g in ("S1-long", "S1"))
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def public(study):
    """假的公開正常窗：80 窗，照 ``student_followup.py public`` 寫的格式。"""
    folder, rng = study.root / "public", np.random.default_rng(5)
    folder.mkdir()
    windows = raw_windows(rng, 80, 5000)
    windows["window_uid"] = rng.permutation(windows["window_uid"])
    np.savez(folder / "windows.npz", **windows)
    manifest = read(study.shared / "manifest.json") | {"window_table_hash": "table"}
    shared = study.root / "shared-hashed"  # 正式的 shared 有窗總表的雜湊
    shared.mkdir()
    (shared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (shared / "dev.npz").write_bytes((study.shared / "dev.npz").read_bytes())
    made = {"source": "public_normal", "window_table_hash": "table", "windows": 80}
    made |= {
        "id_vocab": [100, 101, 102],
        "window_uid_sha256": data.uid_digest(windows["window_uid"]),
    }
    (folder / "manifest.json").write_text(json.dumps(made), encoding="utf-8")
    return SimpleNamespace(folder=folder, shared=shared, raw=windows, manifest=made)


def fill_options(study, public, out, **changes):
    values = {"fill_source": "public", "public_windows": public.folder, "shared": public.shared}
    group = changes.pop("group", "S1+dense")
    return options(study, group, out, **(values | changes))


def test_public_filling_uses_only_the_public_windows(study, public, tmp_path, monkeypatch):
    seen, masked = [], fm_train.FMStudent.masked_nll

    def spy(self, x, mask):
        seen.append(x)
        return masked(self, x, mask)

    monkeypatch.setattr(fm_train.FMStudent, "masked_nll", spy)
    monkeypatch.setattr(fm_train.FMStudent, "top5_nll", lambda self, x: self.pack_outputs(x)[0])
    assert not (public.shared / "local.npz").exists()  # 有去讀本地窗就會出錯
    fm_train.train(fill_options(study, public, tmp_path / "out"))
    config = read(tmp_path / "out/config.json")
    assert {k: v for k, v in config.items() if k not in OLD_FIELDS} == {
        "fill_source": "public",
        "fill_path": str(public.folder),
        "fill_windows": 80,
        "fill_uid_sha256": data.uid_digest(public.raw["window_uid"]),
        "fill_batches_per_pass": 2,
    }
    assert config["local_uid_sha256"] is None and config["local_fill"] is True
    assert (config["local_windows"], config["local_batches_per_pass"]) == (0, 0)
    assert set(read(tmp_path / "out/metrics.json")["loss"][-1]) == {
        "step",
        "public_mlm",
        "fm_score_msg",
    }
    # 80 窗一輪兩批：前 32 窗、後 48 窗，照檔案裡的順序
    want = data.encode(public.raw, np.array([100, 101, 102]))
    for x, part in zip(seen, (slice(0, 32), slice(32, 80)) * 2, strict=True):
        assert all(torch.equal(got, w[part]) for got, w in zip(x, want, strict=True))


@pytest.mark.parametrize(
    "changes",
    [
        *({"group": g} for g in ("S1", "S1-long", "S1+score", "S1+dense-nofill", "C", "S1+pool")),
        {"group": "main-dense", "feat": "msg32"},
        *({"pack_subset": x} for x in ("attack5", "normal", "unseen")),
        {"pack_subset": "attack1", "score_weight": "teacher-top"},
        {"held_family": "fuzzing"},
        {"held_family": "fuzzing", "pack_refill": "all"},
        {"shuffle_targets": 2313},
        {"public_windows": None},
        {"fill_source": None},
    ],
)
def test_fill_source_is_refused_outside_its_registration(study, public, tmp_path, changes):
    with pytest.raises(ValueError, match="fill-source"):
        fm_train.train(fill_options(study, public, tmp_path / "out", **changes))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "local"},
        {"window_table_hash": "other"},
        {"id_vocab": [100, 101]},
        {"windows": 81},
        {"window_uid_sha256": "other"},
    ],
)
def test_public_windows_must_match_their_manifest(study, public, tmp_path, changes):
    folder = tmp_path / "public"
    folder.mkdir()
    np.savez(folder / "windows.npz", **public.raw)
    (folder / "manifest.json").write_text(json.dumps(public.manifest | changes), encoding="utf-8")
    with pytest.raises(ValueError):
        fm_train.train(fill_options(study, public, tmp_path / "out", public_windows=folder))
    assert not (tmp_path / "out").exists()


# 放回：全部類型的知識包有 1,000 個正常窗、300 個攻擊窗，5% 是 53 個攻擊窗


def refill_case(family="fuzzing"):
    rng = np.random.default_rng(6)
    all_uids = np.sort(rng.choice(np.arange(10_000, 40_000, 2), 1300, replace=False))  # 都是偶數
    attack = rng.permutation(np.arange(1300) < 300)
    families = np.where(attack, rng.choice(["fuzzing", "accelerator"], 1300), "normal")
    mine = families == family
    added = rng.permutation(np.arange(10_001, 40_001, 2))[: mine.sum()]  # 補進來的都是奇數
    held_uids = np.sort(np.concatenate([all_uids[~mine], added]))
    return held_uids, all_uids, attack, families, np.sort(added)


@pytest.mark.parametrize("family", ["fuzzing", "accelerator"])
def test_refill_puts_back_the_registered_windows(monkeypatch, family):
    held_uids, all_uids, attack, families, added = refill_case(family)
    picked = np.random.default_rng(2315).choice(np.flatnonzero(attack), 53, replace=False)
    want = np.sort(all_uids[picked[families[picked] == family]])
    monkeypatch.setitem(fm_train.REFILL_WINDOWS, family, len(want))
    back, keep = fm_train.refill_rows(held_uids, all_uids, attack, families, family)
    assert np.sort(all_uids[back]).tolist() == want.tolist() and 0 < len(want) < 53
    # 拿掉的是補進來的窗裡，編號最小的同樣數量；原本就在的一個都不動
    gone = np.setdiff1d(held_uids, held_uids[keep])
    assert gone.tolist() == added[: len(want)].tolist()
    assert len(keep) + len(back) == len(held_uids)


def test_refill_stops_when_the_windows_are_wrong(monkeypatch):
    held_uids, all_uids, attack, families, _ = refill_case()
    with pytest.raises(ValueError, match="are registered"):  # 登記的是 3 窗，這裡不是
        fm_train.refill_rows(held_uids, all_uids, attack, families, "fuzzing")
    picked = np.random.default_rng(2315).choice(np.flatnonzero(attack), 53, replace=False)
    want = all_uids[picked[families[picked] == "fuzzing"]]
    monkeypatch.setitem(fm_train.REFILL_WINDOWS, "fuzzing", len(want))
    inside = np.sort(np.append(held_uids, want[0]))
    with pytest.raises(ValueError, match="already has"):
        fm_train.refill_rows(inside, all_uids, attack, families, "fuzzing")
    few = np.concatenate([held_uids[held_uids % 2 == 0], held_uids[held_uids % 2 == 1][:2]])
    with pytest.raises(ValueError, match="Only 2 added"):
        fm_train.refill_rows(few, all_uids, attack, families, "fuzzing")


def test_registered_refill_counts():
    assert fm_train.REFILL_WINDOWS == {
        "accelerator": 79,
        "correlated_signal": 45,
        "fuzzing": 3,
        "max_speedometer": 141,
        "reverse_light_off": 40,
        "reverse_light_on": 47,
    }
    assert sum(fm_train.REFILL_WINDOWS.values()) == 355  # 2.3-21 佔 5% 那一份的全部攻擊窗
    assert set(fm_train.REFILL_WINDOWS) == set(data.FAMILIES)


@pytest.fixture
def two_packs(study, tmp_path, monkeypatch):
    """全部類型的知識包（``study.pack``）和藏起 fuzzing 的那一份：130 窗，6 個攻擊窗是 5%。"""
    packs, meta = {}, {"fm_sha256": "fixture", "window_table_hash": "table"}
    with np.load(study.pack / "windows.npz") as z:
        windows = dict(z)
    nll = study.answers["fm_score_msg"]
    mine = study.family == "fuzzing"
    rng = np.random.default_rng(9)
    extra = raw_windows(rng, int(mine.sum()), 900)  # 編號比原本的都小
    extra_nll = rng.normal(9, 1, (int(mine.sum()), WINDOW)).astype(np.float32)
    held = {k: np.concatenate([extra[k], v[~mine]]) for k, v in windows.items()}
    for name, raw, msg, family in (
        ("all", windows, nll, None),
        ("held", held, np.concatenate([extra_nll, nll[~mine]]) + 0.25, "fuzzing"),
    ):
        folder = packs[name] = tmp_path / name
        folder.mkdir()
        uids = raw["window_uid"]
        np.savez(folder / "windows.npz", **raw)
        np.savez(folder / "fm_msg_nll.npz", window_uid=uids, msg_nll=msg)
        made = meta | {"held_family": family, "window_uid_sha256": data.uid_digest(uids)}
        (folder / "manifest.json").write_text(json.dumps(made), encoding="utf-8")
        packs[name + "-raw"], packs[name + "-nll"] = raw, msg
    (packs["all"] / "labels.npz").write_bytes((study.pack / "labels.npz").read_bytes())
    attack = np.flatnonzero(study.attack)
    picked = np.random.default_rng(2315).choice(attack, round(100 * 0.05 / 0.95), replace=False)
    packs["back"] = np.sort(picked[study.family[picked] == "fuzzing"])
    assert 0 < len(packs["back"]) < mine.sum()
    monkeypatch.setitem(fm_train.REFILL_WINDOWS, "fuzzing", len(packs["back"]))
    return packs


def refill_options(study, packs, out, **changes):
    values = {"pack": packs["held"], "held_family": "fuzzing", "pack_refill": packs["all"]}
    return options(study, changes.pop("group", "S1+dense"), out, **(values | changes))


def test_refilled_pack_is_what_the_training_sees(study, two_packs, tmp_path, monkeypatch):
    goals, seen = [], []
    mse, outputs = fm_train.F.mse_loss, fm_train.FMStudent.pack_outputs

    def spy(got, goal):
        goals.append(goal.numpy())
        return mse(got, goal)

    def spy_windows(self, x, messages=False):
        if messages:
            seen.append(x)
        return outputs(self, x, messages)

    monkeypatch.setattr(fm_train.F, "mse_loss", spy)
    monkeypatch.setattr(fm_train.FMStudent, "pack_outputs", spy_windows)
    fm_train.train(refill_options(study, two_packs, tmp_path / "out"))
    held, back, n = two_packs["held-raw"], two_packs["back"], len(two_packs["back"])
    # 自己組一次：拿掉編號最小的 n 窗，放回的窗和分數都來自全部類型的那一份，照編號排
    uids = np.concatenate([held["window_uid"][n:], two_packs["all-raw"]["window_uid"][back]])
    order = np.argsort(uids)
    raw = {k: np.concatenate([held[k][n:], two_packs["all-raw"][k][back]])[order] for k in held}
    answers = np.concatenate([two_packs["held-nll"][n:], two_packs["all-nll"][back]])[order]
    config = read(tmp_path / "out/config.json")
    assert list(config) == [*OLD_FIELDS, *REFILL_FIELDS]
    assert {k: config[k] for k in REFILL_FIELDS} == {
        "pack_refill": str(two_packs["all"]),
        "pack_refill_pack_uid_sha256": data.uid_digest(two_packs["all-raw"]["window_uid"]),
        "pack_refill_windows": n,
        "pack_refill_uid_sha256": data.uid_digest(two_packs["all-raw"]["window_uid"][back]),
        "pack_removed_uid_sha256": data.uid_digest(held["window_uid"][:n]),
        "pack_windows": 130,
        "pack_used_uid_sha256": data.uid_digest(uids[order]),
    }
    assert config["held_family"] == "fuzzing" and config["pack"] == str(two_packs["held"])
    assert config["pack_uid_sha256"] == data.uid_digest(held["window_uid"])
    batches = torch.randperm(130, generator=torch.Generator().manual_seed(30)).numpy()[:128]
    answers = (answers - answers.mean()) / answers.std()  # 整份重新標準化
    np.testing.assert_allclose(np.concatenate(goals), answers[batches], rtol=1e-5, atol=1e-6)
    want = data.encode(raw, np.array([100, 101, 102]))
    for i, field in enumerate(Windows._fields):
        got = torch.cat([x[i] for x in seen])
        assert torch.equal(got, want[i][torch.as_tensor(batches)]), field


def edit_manifest(folder, **changes):
    path = folder / "manifest.json"
    path.write_text(json.dumps(read(path) | changes), encoding="utf-8")


@pytest.mark.parametrize(
    ("which", "changes", "word"),
    [
        ("all", {"fm_sha256": "another Teacher"}, "fm_sha256"),
        ("held", {"fm_sha256": "another Teacher"}, "fm_sha256"),
        ("all", {"window_table_hash": "other"}, "window_table_hash"),
        ("all", {"held_family": "accelerator"}, "every family"),
        ("held", {"held_family": "accelerator"}, "every family"),
        ("held", {"held_family": None}, "every family"),
        ("all", {"window_uid_sha256": "other"}, "manifest"),
        ("held", {"window_uid_sha256": "other"}, "manifest"),
    ],
)
def test_refill_stops_when_the_packs_do_not_match(study, two_packs, tmp_path, which, changes, word):
    edit_manifest(two_packs[which], **changes)
    with pytest.raises(ValueError, match=word):
        fm_train.train(refill_options(study, two_packs, tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_refill_stops_when_the_count_is_not_the_registered_one(
    study, two_packs, tmp_path, monkeypatch
):
    monkeypatch.setitem(fm_train.REFILL_WINDOWS, "fuzzing", len(two_packs["back"]) + 1)
    with pytest.raises(ValueError, match="registered"):
        fm_train.train(refill_options(study, two_packs, tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "changes",
    [
        *({"group": g} for g in ("S1", "S1-long", "S1+score", "S1+dense-nofill", "C")),
        {"held_family": None},
        {"pack_subset": "attack5"},
        {"shuffle_targets": 2313},
    ],
)
def test_pack_refill_is_refused_outside_its_registration(study, two_packs, tmp_path, changes):
    with pytest.raises(ValueError, match="pack-refill|pack-subset"):
        fm_train.train(refill_options(study, two_packs, tmp_path / "out", **changes))
    assert not (tmp_path / "out").exists()
