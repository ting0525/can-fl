"""2.3-11 FM-guided Student: shapes, parameter budgets, fusion, schedules, PCA and pack nesting."""

import json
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
