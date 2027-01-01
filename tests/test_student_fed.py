"""2.3-25：聯邦訓練迴圈的測試，用假資料，不讀 ROAD。"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import student_federated as fed
import torch

from canfl.fleet import faults
from canfl.student import data, fm_fed, fm_fl, fm_train
from canfl.student.model import WINDOW, Windows

CARS = {"car1": ["road:A"], "car2": ["road:B", "diag"], "car3": ["bench"]}


def fake_context():
    """road 40 窗分在兩段，順序故意打亂；diag 6、bench 9；最後一窗沒有人要。"""
    n = 40 + 6 + 9 + 1
    table = np.zeros(n, dtype=[("seg", "i4"), ("start", "i4")])
    rec = np.array(["road"] * 40 + ["diag"] * 6 + ["bench"] * 9 + ["other"])
    road = np.random.default_rng(1).permutation(40)
    table["seg"][:40], table["start"][:40] = road // 25, (road % 25) * 128
    table["start"][40:] = np.arange(16) * 128
    return SimpleNamespace(table=table, recordings=rec)


def fake_windows(n, n_ids=5, seed=0):
    rng = np.random.default_rng(seed)
    return Windows(
        torch.as_tensor(rng.integers(0, n_ids, (n, WINDOW))),
        torch.as_tensor(rng.integers(0, 256, (n, WINDOW, 8))),
        torch.full((n, WINDOW), 8),
        torch.as_tensor(rng.random((n, WINDOW, 2)), dtype=torch.float32),
    )


def small_model(seed=0):
    torch.manual_seed(seed)
    return fm_train.FMStudent(5, width=16, layers=1, dense=True)


def test_cars_match_the_old_split_and_reach_other_windows():
    context = fake_context()
    uids = np.arange(55)
    points = fm_fed.split_points(context, uids, CARS)
    names = fm_fed.car_of(context, uids, CARS, points)
    for car, pos in fm_fl.car_indices(context, uids, CARS).items():
        np.testing.assert_array_equal(np.flatnonzero(names == car), pos)
    assert fm_fed.car_of(context, np.array([55]), CARS, points)[0] == ""
    # 只拿一部分的窗去問，分到的車要一樣（校準窗、開發窗就是這樣用）
    some = np.array([3, 17, 25, 41, 50])
    np.testing.assert_array_equal(fm_fed.car_of(context, some, CARS, points), names[some])


def test_a_window_with_two_owners_stops():
    context = fake_context()
    with pytest.raises(ValueError, match="more than one car"):
        fm_fed.car_of(context, np.arange(55), {"a": ["bench"], "b": ["bench"]}, {})


def test_steps_and_rounds_are_the_registered_ones():
    sizes = (20788, 25921, 20793, 29013, 16098)
    steps = [fm_fed.steps_per_round(n) for n in sizes]
    assert steps == [195, 244, 195, 272, 151]
    assert (fm_fed.ROUNDS, fm_fed.WARM, fm_fed.SHARE) == (60, 50, 0.30)
    assert fm_fed.GROUPS == {"B": (True, False), "C": (False, True), "D": (True, True)}


def run_group(average, pack_on, rounds=3, warm=1, cars=2, offline=None):
    local, pack = fake_windows(24, seed=1), fake_windows(40, seed=2)
    target = torch.randn(40, WINDOW, generator=torch.Generator().manual_seed(3))
    parts = {f"car{i}": np.arange(i, 24, cars) for i in range(cars)}
    team = {n: fm_fed.Car(n, i, p, 7, 40) for i, (n, p) in enumerate(parts.items())}
    seen = []

    def train_car(net, car, r):
        before = fm_fed.state(net)
        on = pack_on and r > warm
        row, _ = fm_fed.one_round(net, car, local, pack, target, torch.device("cpu"), 2, on, r)
        seen.append((r, car.name, before, row))
        return row

    model = small_model()
    first = fm_fed.state(model)
    sizes = {"car0": 1, "car1": 3} if cars == 2 else {n: 1 for n in team}
    own, logs = fm_fed.simulate(
        model, team, sizes, average, train_car, rounds, lambda r, states: None, offline
    )
    return own, logs, seen, first


def test_same_start_and_same_batches_with_and_without_averaging():
    alone, _, seen_b, first = run_group(average=False, pack_on=True)
    fed, _, seen_d, _ = run_group(average=True, pack_on=True)
    assert [x[:2] for x in seen_b] == [x[:2] for x in seen_d]
    for (r, _, before, row), other in zip(seen_b, seen_d, strict=True):
        if r == 1:  # 第一輪還沒平均過：每台車完全一樣
            assert row == other[3]
            assert all(torch.equal(before[k], first[k]) for k in first)
    assert all(torch.equal(fed["car0"][k], fed["car1"][k]) for k in first)
    assert any(not torch.equal(alone["car0"][k], alone["car1"][k]) for k in first)


def test_one_car_alone_equals_one_car_federated():
    alone, *_ = run_group(average=False, pack_on=True, cars=1)
    fed, *_ = run_group(average=True, pack_on=True, cars=1)
    for k, v in alone["car0"].items():
        torch.testing.assert_close(v, fed["car0"][k])


def cut_plan(rounds, **gone):
    """斷線的排程，輪次從 0 算。"""
    late = {car: [] for car in gone}
    return {"rounds": rounds, "cut": "upload", "offline": gone, "late": late, "slow": []}


def test_offline_cars_train_once_for_nothing_and_then_stand_still():
    """car0 第 2 輪（編號 1）上傳時斷線、第 3 輪整輪不在；第 2、3 輪 car1 也不在，所以沒有人交。"""
    plan = cut_plan(5, car0=[1, 2], car1=[1, 2, 3])
    own, logs, seen, first = run_group(True, True, rounds=5, offline=plan)
    assert [x["came"] for x in logs] == [["car0", "car1"], [], [], ["car0"], ["car0", "car1"]]
    trained = [(r, car) for r, car, *_ in seen]
    both = [(r, f"car{i}") for r in (1, 2) for i in (0, 1)]
    assert trained == [*both, (4, "car0"), (5, "car0"), (5, "car1")]

    def start_of(r, car):
        return next(before for a, b, before, _ in seen if (a, b) == (r, car))

    def same(a, b):
        return all(torch.equal(a[k], b[k]) for k in first)

    # 第 2 輪練的都丟掉了、第 3 輪沒有人在：第 4 輪還是從第 1 輪平均完的模型開始
    assert same(start_of(2, "car0"), start_of(4, "car0"))
    assert not same(start_of(4, "car0"), start_of(5, "car0"))
    assert same(start_of(5, "car0"), start_of(5, "car1")) and same(own["car0"], own["car1"])
    # 第 4 輪只有 car0 交，平均就是它自己；手動接著練一次要完全一樣，包含斷線前用掉的窗和亂數
    local, pack = fake_windows(24, seed=1), fake_windows(40, seed=2)
    target = torch.randn(40, WINDOW, generator=torch.Generator().manual_seed(3))
    car, model = fm_fed.Car("car0", 0, np.arange(0, 24, 2), 7, 40), small_model()
    for r, scores in ((1, False), (2, True), (4, True)):  # 沒有第 3 輪
        model.load_state_dict(start_of(r, "car0"))
        fm_fed.one_round(model, car, local, pack, target, torch.device("cpu"), 2, scores, r)
    alone = fm_fl.average([fm_fed.state(model)], [1])
    assert same(alone, start_of(5, "car0"))


def test_a_plan_in_which_nobody_is_ever_offline_changes_nothing():
    plain, logs, *_ = run_group(True, True)
    planned, other, *_ = run_group(True, True, offline=cut_plan(3, car0=[], car1=[]))
    assert all(torch.equal(plain["car0"][k], planned["car0"][k]) for k in plain["car0"])
    assert [x["losses"] for x in logs] == [x["losses"] for x in other]


def test_average_is_weighted_by_windows():
    a, b = {"w": torch.tensor([0.0])}, {"w": torch.tensor([4.0])}
    assert fm_fl.average([a, b], [1, 3])["w"].item() == 3.0


def test_scores_start_after_the_warm_rounds_and_only_with_a_pack():
    _, logs, *_ = run_group(average=True, pack_on=True)
    assert [set(x["losses"]["car0"]) for x in logs] == [
        {"local_mlm"},
        {"local_mlm", "fm_score_msg"},
        {"local_mlm", "fm_score_msg"},
    ]
    _, logs, *_ = run_group(average=True, pack_on=False)
    assert all(set(x["losses"]["car0"]) == {"local_mlm"} for x in logs)


def test_pack_batches_cover_the_pack_before_repeating():
    car = fm_fed.Car("car0", 0, np.arange(5), 0, 70)
    first = torch.cat([car.pack_batch() for _ in range(3)])
    assert sorted(first.tolist()) == list(range(70))
    assert len(car.pack_batch()) == 32


def test_targets_are_standardised_over_the_whole_pack(tmp_path):
    uids = np.arange(4)
    nll = np.random.default_rng(0).random((4, WINDOW)).astype(np.float32)
    np.savez(tmp_path / "fm_msg_nll.npz", window_uid=uids, msg_nll=nll)
    got = fm_fed.pack_targets(tmp_path, uids)
    assert abs(float(got.mean())) < 1e-5 and abs(float(got.std(correction=0)) - 1) < 1e-5
    with pytest.raises(AssertionError):
        fm_fed.pack_targets(tmp_path, uids[::-1])


# ---- 從真的檔案格式開始，走完整個 ``train`` 和打分前的分車 ----


def raw_windows(uids, n_ids=5):
    rng = np.random.default_rng(int(uids[0]))
    shape = (len(uids), WINDOW)
    return {
        "window_uid": np.asarray(uids),
        "ts": np.sort(rng.random(shape), axis=1),
        "can_id": rng.integers(100, 100 + n_ids, shape).astype(np.uint16),
        "dlc": np.full(shape, 8, np.uint8),
        "data": rng.integers(0, 256, (*shape, 8)).astype(np.uint8),
        "gap_ms": rng.random(shape).astype(np.float32),
    }


@pytest.fixture
def files(tmp_path, monkeypatch):
    """本地窗 0～54（3 台車）；55 以後是知識包；開發集和校準窗跟本地窗同樣的錄製。"""
    base = fake_context()
    context = SimpleNamespace(
        table=np.concatenate([base.table[:55]] * 3),
        recordings=np.concatenate([base.recordings[:55]] * 3),
        hash="fake",
    )
    local, dev, cal = np.arange(55), np.arange(55, 110), np.arange(110, 165)
    pack = np.arange(55, 75)
    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "pack").mkdir()
    label = np.zeros(55, int)
    label[::5] = 1
    np.savez(shared / "local.npz", **raw_windows(local))
    extra = {"recording_group": context.recordings[dev]}
    np.savez(shared / "dev.npz", **raw_windows(dev), label=label, **extra)
    np.savez(shared / "cal.npz", **raw_windows(cal), label=np.zeros(55, int), **extra)
    np.savez(tmp_path / "pack/windows.npz", **raw_windows(pack))
    scores = np.random.default_rng(0).random((len(pack), WINDOW)).astype(np.float16)
    np.savez(tmp_path / "pack/fm_msg_nll.npz", window_uid=pack, msg_nll=scores)
    manifest = {"id_vocab": list(range(100, 105)), "local_uid_sha256": data.uid_digest(local)}
    manifest["window_table_hash"] = "fake"
    (shared / "manifest.json").write_text(json.dumps(manifest))
    manifest = {"window_uid_sha256": data.uid_digest(pack), "window_table_hash": "fake"}
    (tmp_path / "pack/manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "cars.json").write_text(json.dumps(CARS))
    monkeypatch.setattr(data.RoadWindows, "load", staticmethod(lambda: context))
    monkeypatch.setitem(fm_train.SIZES, "M", (16, 1))
    return SimpleNamespace(root=tmp_path, context=context, dev=dev)


def train_files(files, group, seed=0, program=fm_fed, name=""):
    out = files.root / f"{group}-s{seed}{name}"
    program.main(
        f"--group {group} --seed {seed} --device cpu --smoke --cars {files.root}/cars.json "
        f"--shared {files.root}/shared --calibration {files.root}/shared/cal.npz "
        f"--pack {files.root}/pack --out {out}".split()
    )
    return out


def test_training_runs_from_files_in_the_real_format(files):
    b, c, d = (train_files(files, g) for g in "BCD")
    assert sorted(p.name for p in b.glob("*.pt")) == ["car1.pt", "car2.pt", "car3.pt"]
    for out in (c, d):
        assert [p.name for p in out.glob("*.pt")] == ["global.pt"]
        assert sorted(p.name for p in (out / "rounds").iterdir()) == ["01.pt", "02.pt"]
        last, final = torch.load(out / "rounds/02.pt"), torch.load(out / "global.pt")
        assert all(torch.equal(last[k], final[k]) for k in final)
        assert set(json.loads((out / "metrics.json").read_text())["curve"]) == {"2"}
    config = json.loads((d / "config.json").read_text())
    assert config["cars"] == {"car1": 20, "car2": 26, "car3": 9}
    assert config["score_from_round"] == 2 and config["steps_per_round"] == dict.fromkeys(CARS, 2)
    # 第 1 輪還沒有知識包的分數，所以 C 和 D 一樣；第 2 輪才不一樣
    first = [torch.load(out / "rounds/01.pt") for out in (c, d)]
    assert all(torch.equal(first[0][k], first[1][k]) for k in first[0])
    assert any(not torch.equal(last[k], torch.load(c / "global.pt")[k]) for k in last)


def test_training_from_files_with_a_plan(files):
    def train(name, plan, group="D", short="5 2 0.9"):
        (files.root / f"{name}.json").write_text(json.dumps(plan))
        fm_fed.main(
            f"--group {group} --seed 0 --device cpu --smoke --short {short} "
            f"--offline {files.root}/{name}.json --cars {files.root}/cars.json "
            f"--shared {files.root}/shared --calibration {files.root}/shared/cal.npz "
            f"--pack {files.root}/pack --out {files.root}/{name}".split()
        )
        return files.root / name

    plan = cut_plan(5, car1=[2], car2=[1, 2, 3], car3=[2, 3])
    out = train("planned", plan)
    assert json.loads((out / "config.json").read_text())["offline"] == plan
    came = [x["came"] for x in json.loads((out / "metrics.json").read_text())["loss"]]
    assert came == faults.arrived(plan) and came[2] == []
    kept = [torch.load(out / f"rounds/{r:02d}.pt") for r in range(1, 6)]
    same = [all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(kept, kept[1:], strict=False)]
    assert same == [False, True, False, False]  # 第 3 輪沒有人交，模型不動
    every_round = {"cut": "round"}
    for i, (bad, group) in enumerate(
        ((plan, "B"), (plan | {"rounds": 4}, "D"), (plan | every_round, "D"))
    ):
        with pytest.raises(ValueError, match="plan"):
            train(f"bad{i}", bad, group)
        assert not (files.root / f"bad{i}").exists()


def test_changed_local_windows_stop(files):
    path = files.root / "shared/manifest.json"
    path.write_text(path.read_text().replace('"local_uid_sha256": "', '"local_uid_sha256": "0'))
    with pytest.raises(ValueError, match="registered manifest"):
        train_files(files, "C")


def test_owners_reads_the_real_files(files, monkeypatch):
    monkeypatch.setattr(fed, "CAR_MAP", str(files.root / "cars.json"))
    vocab, shared = np.arange(100, 105), files.root / "shared"
    local, cal = shared / "local.npz", shared / "cal.npz"
    got = fed.owners(fm_train, fm_fed, files.context, vocab, local, cal, files.dev)
    assert {k: len(v) for k, v in got.items()} == {"cal_a_car": 27, "cal_b_car": 28, "dev_car": 55}
    # 開發集跟本地窗是同一批錄製、同一個順序，所以分法要跟訓練時一樣
    np.testing.assert_array_equal(
        got["dev_car"], np.load(train_files(files, "B") / "car-uids.npz")["car"]
    )


def test_seeds_of_masks_pack_and_noise_never_meet():
    seeds = {"mask": set(), "pack": set(), "noise": set()}
    for s in range(5):
        for i in range(5):
            car = fm_fed.Car("x", i, np.arange(9), s, 3)
            seeds["mask"].add(car.masks.initial_seed())
            seeds["pack"].add(car.order.initial_seed())
            for r in range(1, fm_fed.ROUNDS + 1):
                car.noise(r)
                seeds["noise"].add(torch.initial_seed())
    assert [len(v) for v in seeds.values()] == [25, 25, 1500]
    assert len(set().union(*seeds.values(), range(5))) == 1555


@pytest.mark.parametrize("group", ["B", "C", "D"])
def test_options_for_the_platform_did_not_change_the_simulation(files, group):
    """2.3-25 的 15 次是用凍結的那一版（提交 50f806d）練的。"""
    path = Path(__file__).parent / "frozen_2_3_25/fm_fed.py"
    spec = importlib.util.spec_from_file_location("frozen_fm_fed", path)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    old = train_files(files, group, program=frozen, name="-old")
    new = train_files(files, group)
    saved = sorted(p.relative_to(old) for p in old.rglob("*.pt"))
    assert saved and saved == sorted(p.relative_to(new) for p in new.rglob("*.pt"))
    for p in saved:
        a, b = torch.load(old / p), torch.load(new / p)
        assert all(torch.equal(a[k], b[k]) for k in a)
