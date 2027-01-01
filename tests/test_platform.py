"""平台和單機模擬要算出一模一樣的模型（模組 4.4），用假資料，不讀 ROAD。

同一份假的 ROAD 檔先匯出成車隊的檔，再跑兩次：記憶體版傳輸，和真的 HTTP 伺服器加三個分開的車端程式。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from test_student_fed import CARS, files, train_files  # noqa: F401  (files is a fixture)

from canfl import events
from canfl.car.agent import Agent
from canfl.car.trainer import StudentTrainer
from canfl.events import EventLog
from canfl.fl.__main__ import build
from canfl.fleet import export
from canfl.student import data, fm_fed, fm_train
from canfl.transport.memory import MemoryTransport
from canfl.types import TrainConfig, from_npz, to_npz

ROUNDS, WARM, SHARE, SEED = 4, 2, 0.9, 3
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def one_thread():
    """車端預設 1 條執行緒。執行緒數不同，浮點數加總的順序就不同，會差到 1e-7。"""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def export_fleet(root, *more):
    line = (
        f"--cars {root}/cars.json --shared {root}/shared --calibration {root}/shared/cal.npz "
        f"--pack {root}/pack --seeds {SEED} --out {root}/fleet"
    )
    export.main([*line.split(), *more])


@pytest.fixture
def fleet(files):  # noqa: F811
    export_fleet(files.root)
    return files.root


def simulation(root, group="D", rounds=ROUNDS, plan=None):
    out = root / f"sim-{group}"
    more = [] if plan is None else ["--offline", str(plan)]
    fm_fed.main(
        f"--group {group} --seed {SEED} --device cpu --smoke --short {rounds} {WARM} {SHARE} "
        f"--cars {root}/cars.json --shared {root}/shared --calibration {root}/shared/cal.npz "
        f"--pack {root}/pack --out {out}".split()
        + more
    )
    return [torch.load(out / f"rounds/{r:02d}.pt") for r in range(1, rounds + 1)]


def settings(root, **changes):
    return {
        "run": "check",
        "fleet": str(root / "fleet"),
        "pack": "K-all",
        "seed": SEED,
        "rounds": ROUNDS,
        "scores_from": WARM,
        "share": SHARE,
        "heartbeat_s": 0.05,
    } | changes


def same_models(folder, want, versions=None):
    for r, weights in enumerate(want, 1):
        version = r if versions is None else versions[r - 1]
        got, _ = from_npz((folder / f"models/v{version:03d}.npz").read_bytes())
        assert set(got) == set(weights)
        for k, v in weights.items():
            want_k = v.numpy()
            np.testing.assert_array_equal(got[k], want_k, err_msg=f"round {r}, {k}")
            assert got[k].dtype == want_k.dtype and got[k].tobytes() == want_k.tobytes()


def test_every_car_gets_exactly_its_own_windows(fleet, files):  # noqa: F811
    shared = fleet / "shared"
    local, cal = (dict(np.load(shared / f"{n}.npz")) for n in ("local", "cal"))
    points = fm_fed.split_points(files.context, local["window_uid"], CARS)
    halves = np.full(len(cal["window_uid"]), "B")
    halves[fm_train.calibration_halves(len(halves))[0]] = "A"
    seen = {"local": [], "calibration": []}
    for car in CARS:
        folder = fleet / "fleet/cars" / car
        names = sorted(p.name for p in folder.iterdir())
        assert names == ["calibration.npz", "car.json", "local.npz"]
        for name, source in (("local", local), ("calibration", cal)):
            got = dict(np.load(folder / f"{name}.npz"))
            mine = fm_fed.car_of(files.context, source["window_uid"], CARS, points) == car
            seen[name].append(got["window_uid"])
            for key in export.WINDOW_KEYS:
                np.testing.assert_array_equal(got[key], source[key][mine])
            if name == "calibration":
                np.testing.assert_array_equal(got["half"], halves[mine])
    for name, source in (("local", local), ("calibration", cal)):
        assert sorted(np.concatenate(seen[name])) == sorted(source["window_uid"])


def rewrite(path, **changes):
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_export_refuses_data_that_does_not_fit(files):  # noqa: F811
    root = files.root
    manifest, pack = root / "shared/manifest.json", root / "pack/manifest.json"
    good = {p: p.read_text() for p in (manifest, pack, root / "cars.json")}

    def refused(match, path, **changes):
        rewrite(path, **changes)
        with pytest.raises(ValueError, match=match):
            export_fleet(root)
        path.write_text(good[path])
        os.rename(root / "fleet", root / f"broken-{len(list(root.iterdir()))}")

    refused("of this machine", manifest, window_table_hash="other")
    refused("registered manifest", manifest, local_uid_sha256="0")
    refused("differ from their manifest", pack, window_uid_sha256="0")
    refused("made from other windows", pack, window_table_hash="other")
    refused("belong to no car", root / "cars.json", car2=["diag"])  # 少了一半的 road
    windows = dict(np.load(root / "pack/windows.npz"))
    windows["window_uid"] = np.arange(20)  # 本地的窗混進知識包
    scores = dict(np.load(root / "pack/fm_msg_nll.npz")) | {"window_uid": np.arange(20)}
    np.savez(root / "pack/windows.npz", **windows)
    np.savez(root / "pack/fm_msg_nll.npz", **scores)
    refused("all the others", pack, window_uid_sha256=data.uid_digest(np.arange(20)))


@pytest.mark.parametrize("group", ["C", "D"])
def test_platform_in_memory_equals_the_simulation(fleet, group):
    want = simulation(fleet, group)
    server, packs = build(settings(fleet, pack="K-all" if group == "D" else None), fleet / "run")
    link, agents = MemoryTransport(server, packs), []
    for car in reversed(CARS):  # 誰先誰後不影響結果
        trainer = StudentTrainer(fleet / "fleet/cars" / car, SEED)
        log = EventLog(fleet / f"{car}.jsonl", src=car)
        agents.append(Agent(car, "check", link, trainer, log, background=False))
    while server.told != set(CARS):
        for agent in agents:
            agent.step()
    same_models(fleet / "run", want)


ENV = os.environ | {"PYTHONPATH": str(REPO / "src"), "PYTHONUNBUFFERED": "1"}


def run_programs(root, name, more=None, **changes):
    """伺服器一個程式、每台車一個程式，走真的 HTTP。回傳每一個的結束碼和伺服器印的字。

    ``more``：{車: 這台車多的設定}。"""
    (root / f"{name}.yaml").write_text(yaml.safe_dump(settings(root, run=name, **changes)))
    command = [sys.executable, "-m", "canfl.fl", "--config", f"{root}/{name}.yaml"]
    command += ["--out", f"{root}/{name}", "--port", "0", "--linger-s", "30"]
    server = subprocess.Popen(command, env=ENV, stdout=subprocess.PIPE, text=True)
    cars = []
    try:
        url = server.stdout.readline().split()[-1]
        for car in CARS:
            config = {"run": name, "car": car, "server": url, "seed": SEED}
            config |= {"data": f"{root}/fleet/cars/{car}", "log": f"{root}/{name}-{car}.jsonl"}
            config |= (more or {}).get(car, {})
            (root / f"{name}-{car}.yaml").write_text(yaml.safe_dump(config))
            line = [sys.executable, "-m", "canfl.car", "--config", f"{root}/{name}-{car}.yaml"]
            cars.append(subprocess.Popen(line, env=ENV))
        codes = [p.wait(90) for p in cars]
        return codes, server.wait(30), server.stdout.read()
    finally:
        for p in (*cars, server):
            p.kill()


def test_server_and_cars_as_separate_programs_equal_the_simulation(fleet):
    want = simulation(fleet)
    assert run_programs(fleet, "http")[:2] == ([0, 0, 0], 0)
    same_models(fleet / "http", want)
    rows = events.read(fleet / "http/coordinator.jsonl")
    updates = [e for e in rows if e["event"] == "update"]
    assert len(updates) == ROUNDS * len(CARS) and all(e["accepted"] for e in updates)
    done = [e for e in events.read(fleet / "http-car1.jsonl") if e["event"] == "train_done"]
    assert [e["round"] for e in done] == list(range(ROUNDS)) and done[0]["done"] == 1.0
    assert set(done[0]["loss"]) == {"local_mlm"} and "fm_score_msg" in done[-1]["loss"]


def test_programs_end_when_cars_are_offline_or_late_in_the_last_round(fleet):
    """正式排程的 5 個種子，最後一輪都有車離線或晚到。"""
    last = ROUNDS - 1
    plan = {"rounds": ROUNDS, "offline": {"car1": [1, last], "car2": [1], "car3": [1]}}
    plan |= {"late": {"car1": [], "car2": [last], "car3": []}}
    (fleet / "plan.json").write_text(json.dumps(plan))
    codes, code, text = run_programs(
        fleet, "faults", faults=f"{fleet}/plan.json", deadline_s=3.0, check_version=True
    )
    assert (codes, code) == ([0, 0, 0], 0) and "not told: []" in text
    rows = events.read(fleet / "faults/coordinator.jsonl")
    closed = [e for e in rows if e["event"] == "aggregate"]
    assert [e["cars"] for e in closed[1:2]] == [[]]  # 整個車隊離線的那一輪
    assert closed[last]["cars"] == ["car3"]
    for car in CARS:
        ends = [e["event"] for e in events.read(fleet / f"faults-{car}.jsonl")[-2:]]
        assert ends == ["end", "usage"]


def test_programs_with_a_cut_line_equal_the_simulation(fleet):
    """4.4-3：第一次上傳才斷、斷了就不練、只在時間到才平均。有一輪沒有人交，最後一輪也有車不在。"""
    gone = {"car1": [1, 2, 5], "car2": [2], "car3": [2, 4, 5]}
    plan = {"rounds": 6, "cut": "upload", "offline": gone, "slow": []}
    (fleet / "plan.json").write_text(json.dumps(plan | {"late": {c: [] for c in CARS}}))
    want = simulation(fleet, rounds=6, plan=fleet / "plan.json")
    rules = {"deadline_s": 5.0, "wait_deadline": True, "check_version": True, "rounds": 6}
    codes, code, text = run_programs(fleet, "cut", faults=f"{fleet}/plan.json", **rules)
    assert (codes, code) == ([0, 0, 0], 0) and "not told: []" in text
    rows = events.read(fleet / "cut/coordinator.jsonl")
    closed = [e for e in rows if e["event"] == "aggregate"]
    assert [e["cars"] for e in closed] == [
        ["car1", "car2", "car3"],
        ["car2", "car3"],
        [],
        ["car1", "car2", "car3"],
        ["car1", "car2"],
        ["car2"],
    ]
    same_models(fleet / "cut", want, [1, 2, 2, 3, 4, 5])
    opened = {e["round"]: e["t"] for e in rows if e["event"] == "round_start"}
    assert all(e["t"] - opened[e["round"]] >= 5 for e in closed)  # 沒有一輪提早關
    done = [e for e in events.read(fleet / "cut-car1.jsonl") if e["event"] == "train_done"]
    assert [(e["round"], e["base_version"]) for e in done] == [
        (0, 0),
        (1, 1),
        (3, 2),
        (4, 3),
        (5, 4),
    ]


def test_a_slow_car_stops_in_time_with_fewer_steps(fleet):
    trainer = StudentTrainer(fleet / "fleet/cars/car2", SEED)
    start, _ = from_npz((fleet / f"fleet/init/seed{SEED}.npz").read_bytes())
    full = trainer.train(start, 0, TrainConfig(share=30.0), limit_s=None)
    assert full.done == 1.0 and full.n_held == 26
    part = trainer.train(start, 1, TrainConfig(share=30.0), limit_s=full.train_s / 3)
    assert 0 < part.done < 1 and part.n_trained == round(part.done * 25) * data.BATCH
    assert 0 < trainer.step_s(TrainConfig()) < full.train_s
    assert trainer.step_s(TrainConfig(scores=True)) == 0
    assert trainer.train(start, 2, TrainConfig(share=30.0), stop=lambda: True) is None
    with pytest.raises(ValueError, match="knowledge pack"):
        trainer.train(start, 3, TrainConfig(scores=True))


@pytest.mark.parametrize("name", ["local.npz", "calibration.npz"])
def test_a_mixed_up_file_of_a_car_stops(fleet, name):
    cars = fleet / "fleet/cars"
    (cars / "car1" / name).write_bytes((cars / "car2" / name).read_bytes())
    with pytest.raises(ValueError, match="exported"):
        StudentTrainer(cars / "car1", SEED)


@pytest.mark.parametrize("name", [f"init/seed{SEED}.npz", "packs/K-all.npz"])
def test_a_mixed_up_file_of_the_server_stops(fleet, name):
    """同名、同形狀、可是內容是別的：伺服器不能啟動。"""
    path = fleet / "fleet" / name
    weights, meta = from_npz(path.read_bytes())
    path.write_bytes(to_npz({k: v[::-1].copy() for k, v in weights.items()}, meta))
    with pytest.raises(ValueError, match="exported"):
        build(settings(fleet), fleet / "run")


def test_an_old_fleet_is_never_overwritten(fleet):
    with pytest.raises(FileExistsError):
        export_fleet(fleet)
