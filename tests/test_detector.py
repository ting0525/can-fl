"""車上的偵測（4.3b）：分數和門檻要跟打分的程式一樣，漏掉的窗要算得出來。全部用假資料。"""

import json
import subprocess
import sys

import detector_report
import numpy as np
import platform_check
import platform_report
import pytest
import torch
import yaml
from test_platform import (  # noqa: F401
    ENV,
    ROUNDS,
    SEED,
    WARM,
    export_fleet,
    one_thread,
    run_programs,
    same_models,
    settings,
    simulation,
)
from test_student_fed import files  # noqa: F401  (fixtures)

from canfl.car import detector
from canfl.car.__main__ import build as build_car
from canfl.car.agent import Agent
from canfl.car.trainer import StudentTrainer
from canfl.events import EventLog, read
from canfl.fl.__main__ import build
from canfl.fleet import export
from canfl.student import data, fm_train, gates
from canfl.teacher.text import same_id_gaps_ms
from canfl.transport.memory import MemoryTransport
from canfl.types import from_npz, to_npz

WINDOW, IDS = data.WINDOW, np.arange(100, 130)


def frames(windows, rng):
    """一段連續的行車紀錄；第 3 窗以後有一個洞（中間的訊息不屬於任何一窗）。"""
    n = (windows + 1) * WINDOW
    ts = 1e9 + np.cumsum(rng.uniform(0.0002, 0.0006, n))
    can_id = rng.choice(IDS, n, p=np.r_[np.full(29, 0.0344), 0.0024])  # 最後一個 ID 很少出現
    raw = {"ts": ts, "can_id": can_id, "dlc": rng.integers(0, 9, n)}
    raw |= {"data": rng.integers(0, 256, (n, 8)), "gap_ms": same_id_gaps_ms(ts, can_id)}
    keep = np.r_[0 : 3 * WINDOW, 4 * WINDOW : n]
    raw = {k: v[keep].reshape(windows, WINDOW, *v.shape[1:]) for k, v in raw.items()}
    return raw | {"window_uid": np.arange(windows)}


@pytest.fixture
def car(tmp_path):
    rng, folder = np.random.default_rng(0), tmp_path / "car"
    folder.mkdir()
    local = frames(8, rng)
    order = rng.permutation(8)  # 檔案裡的順序不是開車的順序
    np.savez(folder / "local.npz", **{k: v[order] for k, v in local.items()})
    cal = frames(60, rng) | {"half": np.resize(["A", "B", "B"], 60)}
    np.savez(folder / "calibration.npz", **cal)
    info = {"car": "car1", "id_vocab": IDS.tolist(), "size": [16, 1]}
    info["files"] = export.hashes(folder, "local.npz", "calibration.npz")
    (folder / "car.json").write_text(json.dumps(info))
    return folder, info, local, cal


def weights(info, seed):
    torch.manual_seed(seed)
    return {k: v.numpy().copy() for k, v in detector.student(info).state_dict().items()}


def test_eight_groups_at_once_give_the_same_score(car):
    _, info, local, _ = car
    model = detector.student(info)
    detector.load(model, weights(info, 2))
    x = data.encode(local, IDS)
    with torch.inference_mode():
        want = model.top5_nll(x).numpy()
        got = [
            float(detector.top5_at_once(model, x.take(slice(i, i + 1), torch.device("cpu"))))
            for i in range(len(want))
        ]
    np.testing.assert_allclose(got, want, rtol=1e-5)


@pytest.mark.parametrize("scores", [True, False])
def test_scores_and_threshold_are_those_of_the_exam(car, tmp_path, scores):
    folder, info, local, cal = car
    w = weights(info, 1)
    path = detector.Calibrator(folder, tmp_path / "models")(7, w, scores)
    _, meta = from_npz(path.read_bytes())

    model = detector.student(info)
    detector.load(model, w)
    half = {h: {k: v[cal["half"] == h] for k, v in cal.items()} for h in "AB"}
    cpu, vocab = torch.device("cpu"), np.array(info["id_vocab"])
    a, b, dev = (
        fm_train.score_windows(model, data.encode(x, vocab), cpu, scores)
        for x in (half["A"], half["B"], local)
    )
    threshold = gates.q99(gates.fuse(a, b))
    assert set(meta["edges"]) == ({"fill", "head"} if scores else {"fill"})
    np.testing.assert_allclose(meta["threshold"], threshold, rtol=1e-5)

    judge = detector.Judge(info, tmp_path / "models")
    judge.take_newest()
    stream = detector.Stream(folder)
    got = [judge(stream.window(i)) for i in range(8)]
    want = gates.fuse(a, dev)
    np.testing.assert_allclose([s for s, _ in got], want, rtol=1e-4, atol=1e-5)
    assert [alarm for _, alarm in got] == [s > meta["threshold"] for s, _ in got]


def test_the_stream_is_the_drive_over_and_over(car):
    folder, _, local, _ = car
    stream = detector.Stream(folder)
    for i in range(20):  # 間隔是錄製時算的，跟訓練時一樣；檔案裡的順序是亂的，播的時候照開車的順序
        got = stream.window(i)
        for k in ("can_id", "dlc", "data", "gap_ms"):
            np.testing.assert_array_equal(got[k], local[k][i % 8])
    due = np.array([stream.due(i) for i in range(20)])
    assert (np.diff(due) > 0).all() and stream.joints == 1
    want = local["ts"][1:3, -1] - local["ts"][:2, -1]  # 連在一起的窗，速度跟錄製時一樣
    np.testing.assert_allclose(np.diff(due)[:2], want, atol=1e-6)
    hole = local["ts"][3, -1] - local["ts"][2, -1]  # 中間少掉的那一段剪掉，不空等
    assert hole > 0.09 and np.diff(due)[2] < 0.06
    np.testing.assert_allclose(np.diff(due)[8:16], np.diff(due)[:8], atol=1e-9)


class FakeStream:
    """每 0.05 秒到一窗。"""

    def due(self, i):
        return 0.05 * (i + 1)

    def window(self, i):
        return i


class FakeJudge:
    """判斷一窗要 ``cost`` 秒。輪到第 ``stall`` 窗以後換模型，多花 ``slow`` 秒。"""

    def __init__(self, time, cost, stall=None, slow=0.0):
        self.time, self.cost, self.stall, self.slow = time, cost, stall, slow
        self.meta = {"version": 1}

    def take_newest(self):
        if self.stall is not None and self.time["now"] > 0.05 * self.stall:
            self.time["now"] += self.slow
            self.meta, self.stall = {"version": 2}, None

    def __call__(self, raw):
        self.time["now"] += self.cost
        return float(raw), raw % 2 == 1


def play(cost, seconds, stall=None, slow=0.0, **how):
    time = {"now": 0.0}

    def sleep(s):
        time["now"] += s + 1e-9

    judge, over = FakeJudge(time, cost, stall, slow), lambda t: t >= seconds
    how |= {"clock": lambda: time["now"], "sleep": sleep}
    _, rows = detector.replay(FakeStream(), judge, over, **how)
    assert [r[0] for r in rows] == list(range(len(rows)))  # 每一窗都剛好一筆，漏掉的也要
    return np.array(rows, dtype=detector.ROW)


def test_a_fast_detector_loses_nothing():
    rows = play(0.02, 2.0)
    assert len(rows) in (39, 40) and not np.isnan(rows["end"]).any()
    np.testing.assert_allclose(rows["end"] - rows["due"], 0.02, atol=1e-6)
    assert rows["alarm"].tolist() == [i % 2 == 1 for i in range(len(rows))]


def test_windows_that_arrive_during_the_last_one_are_not_forgotten():
    """每 50 毫秒到一窗，200 毫秒停；第一窗做到 230 毫秒。100、150、200 到的三窗都要有帳。"""
    rows = play(0.18, 0.2)
    assert len(rows) == 4 and rows["end"][-1] > 0.7


def test_a_slow_detector_loses_windows_and_every_window_is_counted():
    rows = play(0.06, 10.0)
    lost = np.isnan(rows["end"])
    assert len(rows) in (200, 201) and lost.sum() > 10 and (rows["version"] == 1).all()
    wait = (rows["end"] - rows["due"])[~lost]
    assert wait.max() <= 1.0 + 0.06 + 1e-6  # 輪到的時候已經等超過 1 秒就不判斷


def test_a_slow_change_of_the_model_counts_as_waiting():
    rows = play(0.02, 6.0, stall=20, slow=0.5)
    i = np.flatnonzero(rows["version"] == 2)[0]
    assert 0.5 < rows["end"][i] - rows["due"][i] < 0.6 and not np.isnan(rows["end"]).any()
    assert rows["end"][-1] - rows["due"][-1] < 0.1  # 後來追上了
    rows = play(0.02, 6.0, stall=20, slow=1.5)  # 換太久：等它的那一窗也算漏掉
    i = np.flatnonzero(rows["version"] == 2)[0]
    lost = np.flatnonzero(np.isnan(rows["end"]))
    assert lost.min() == i and len(lost) > 5 and len(rows) >= 119


def run_detector(folder, models, out, **how):
    path = out.with_suffix(".yaml")
    path.write_text(
        yaml.safe_dump({"data": str(folder), "models": str(models), "out": str(out)} | how)
    )
    detector.main(["run", "--config", str(path)])
    return json.loads((out / "detector.json").read_text()), np.load(out / "windows.npz")["rows"]


def test_the_program_from_files_to_report(car, tmp_path):
    folder, info, _, _ = car
    (tmp_path / "w.npz").write_bytes(to_npz(weights(info, 1), {"version": 60}))
    line = ["--data", folder, "--weights", tmp_path / "w.npz", "--models", tmp_path / "models"]
    detector.main(["prepare", *map(str, line)])
    about, rows = run_detector(folder, tmp_path / "models", tmp_path / "out", seconds=1.5)
    assert about["first"] == {"version": 60, "head": True} and about["swaps"] == []
    assert len(rows) > 15 and (rows["version"] == 60).all()
    with pytest.raises(FileExistsError):  # 交接的資料夾要是新的，不能混到舊的模型
        detector.main(["prepare", *map(str, line)])
    line[-1] = tmp_path / "v50"
    detector.main(["prepare", *map(str, line), "--version", "50", "--fill-only"])
    _, meta = from_npz((tmp_path / "v50/v050.npz").read_bytes())
    assert set(meta["edges"]) == {"fill"}
    detector_report.main(["--detector", str(tmp_path / "out"), "--out", str(tmp_path / "r")])
    result = json.loads((tmp_path / "r/result.json").read_text())
    assert (
        result["phases"]["other"]["windows"] == len(rows) and result["phases"]["all"]["lost"] == 0
    )
    assert 40 < result["period_ms"] < 65 and result["usage"]["cpu_s"] > 0
    assert "| 訓練中 | 0 | 0 | — |" in (tmp_path / "r/README.md").read_text("utf-8")
    assert list(result["checks"])[1].startswith("全部")
    (tmp_path / "stop").touch()
    with pytest.raises(SystemExit, match="there already"):
        run_detector(folder, tmp_path / "models", tmp_path / "out2", until=str(tmp_path / "stop"))


@pytest.fixture
def made_up(tmp_path):
    """第 0～99 窗訓練中、100～149 校準中，之後換成第 2 版。判斷一窗 20 毫秒，校準中 70。"""
    due = 0.05 * np.arange(1, 201)
    rows = np.zeros(200, dtype=detector.ROW)
    rows["window"], rows["version"], rows["due"], rows["begin"] = np.arange(200), 1, due, due
    rows["version"][150:] = 2
    rows["end"] = due + 0.02
    rows["end"][100:150] += 0.05
    log = [
        {"mono": 900.0, "event": "calibrated", "version": 1, "seconds": 1.0},
        {"mono": 1000 + due[99], "event": "train_done", "train_s": due[99], "abandoned": False},
        {"mono": 1000 + due[149], "event": "calibrated", "version": 2, "seconds": 2.46},
    ]
    about = {"car": "car1", "start": 1000.0, "joints": 0, "cores": [0], "usage": {}}
    about |= {"first": {"version": 1, "head": True}}
    about["swaps"] = [{"version": 2, "head": True, "start": due[149], "seconds": 0.01}]

    def report(src="car1", with_car=True):
        (tmp_path / "car.jsonl").write_text(
            "".join(json.dumps(e | {"src": src}) + "\n" for e in log)
        )
        np.savez(tmp_path / "windows.npz", rows=rows)
        (tmp_path / "detector.json").write_text(json.dumps(about))
        return detector_report.report(tmp_path, tmp_path / "car.jsonl" if with_car else None, 106)

    return rows, log, about, report


def test_the_report_splits_the_time(made_up):
    rows, _, _, report = made_up
    result = report()
    assert [result["phases"][k]["windows"] for k in ("train", "calibrate", "other")] == [
        100,
        50,
        50,
    ]
    assert result["real_time"] and len(result["checks"]) == 4 and result["most_waiting"] == 1
    assert round(result["phases"]["calibrate"]["p99"]) == 70
    assert result["phases"]["train"]["p50"] == pytest.approx(20)
    rows["begin"][10] += 0.11  # 第 10 窗等了 110 毫秒才輪到：連它自己有 3 窗在等
    assert report()["most_waiting"] == 3


def test_what_is_not_real_time(made_up):
    rows, log, about, report = made_up
    good = rows.copy()
    rows["end"][100:101] += 0.05  # 校準中 50 窗有 1 窗超過 106 毫秒：98%，不到 99%
    assert not report()["real_time"] and report()["checks"]["漏 0 窗"]
    rows[:] = good
    rows["end"][10] = np.nan  # 漏一窗
    result = report()
    assert not result["real_time"] and result["phases"]["train"]["lost"] == 1
    assert result["phases"]["train"]["in_time"] == pytest.approx(0.99)
    rows[:] = good
    rows["end"] = rows["begin"] + 0.051  # 每一窗都只慢一點點，可是追不上車流
    assert not report()["checks"]["判斷一窗平均比一窗的車流快"]
    rows[:] = good
    about["first"]["head"] = False  # 訓練和校準的時候只有一個分數：那兩段沒有量到，不能說過
    result = report()
    assert not result["real_time"] and result["fill_only"]["windows"] == 150
    assert report(with_car=False)["real_time"]  # 只偵測的時候，看兩個分數都有的全部窗


def test_records_that_do_not_belong_together_stop(made_up):
    rows, log, _, report = made_up
    with pytest.raises(SystemExit, match="不是這台車"):
        report(src="car2")
    log.pop()  # 沒有第 2 版的校準紀錄：別場的
    with pytest.raises(SystemExit, match="這一場"):
        report()
    rows["window"][5] = 6
    with pytest.raises(SystemExit, match="沒有記到"):
        report()


# ---- 從第 50 輪接著跑 ----


def test_a_later_start_ends_with_the_same_model(files):  # noqa: F811
    """從模擬第 2 輪的模型開始，後面兩輪要逐位元一樣；每一版都交給偵測，門檻跟著走。"""
    root = files.root
    want = simulation(root)
    export_fleet(root, "--later", f"{root}/sim-D/rounds/{WARM:02d}.pt")
    fleet = root / "fleet"
    later = {"first_round": WARM, "start": f"init/round{WARM}.npz"}
    server, packs = build(settings(root, **later), root / "run")
    link, agents = MemoryTransport(server, packs), []
    for car in server.config.cars:
        trainer = StudentTrainer(fleet / "cars" / car, SEED)
        log = EventLog(root / f"{car}.jsonl", src=car)
        hand_over = detector.Calibrator(fleet / "cars" / car, root / "models" / car, log)
        agents.append(Agent(car, "check", link, trainer, log, background=False, on_model=hand_over))
    while [a for a in agents if a.step()]:
        pass
    for r in range(WARM + 1, ROUNDS + 1):
        got, _ = from_npz((root / f"run/models/v{r:03d}.npz").read_bytes())
        assert all(got[k].tobytes() == v.numpy().tobytes() for k, v in want[r - 1].items())
    for car in server.config.cars:
        metas = [from_npz(p.read_bytes())[1] for p in sorted((root / "models" / car).iterdir())]
        assert [m["version"] for m in metas] == [2, 3, 4]
        assert ["head" in m["edges"] for m in metas] == [False, True, True]  # 第 2 版還沒練過分數
        told = [e for e in read(root / f"{car}.jsonl") if e["event"] == "calibrated"]
        assert [e["version"] for e in told] == [2, 3, 4]
    same = platform_check.compare(root / "sim-D", root / "run", ROUNDS)
    assert [(r["round"], r["same"]) for r in same] == [(3, True), (4, True)]
    server.store.log("usage", cpu_s=1.0)
    result = platform_report.report(root / "run", [root / f"{c}.jsonl" for c in server.config.cars])
    assert result["incomplete_rounds"] == [] and result["rounds"] == 2

    for wrong in ({"first_round": WARM}, {"start": later["start"]}):  # 只寫一個就停
        with pytest.raises(ValueError, match="rounds behind it"):
            build(settings(root, **wrong), root / "wrong")
    with pytest.raises(ValueError, match="before the knowledge pack"):
        build(settings(root, **later, scores_from=1), root / "wrong")


def test_the_car_program_hands_over_when_it_is_told_to(files, tmp_path):  # noqa: F811
    export_fleet(files.root)
    car = next(iter(json.loads((files.root / "fleet/fleet.json").read_text())["cars"]))
    c = {"run": "x", "car": car, "server": "http://127.0.0.1:1", "seed": SEED}
    c |= {"data": str(files.root / "fleet/cars" / car), "log": str(tmp_path / "log")}
    assert build_car(c).on_model is None
    agent = build_car(c | {"models": str(tmp_path / "models")})
    assert isinstance(agent.on_model, detector.Calibrator)


def test_a_car_detects_while_it_trains(files):  # noqa: F811
    """三台車走真的 HTTP 訓練，車 1 旁邊另外一個程式在偵測：訓練的結果不變，每一窗都有帳。"""
    root = files.root
    local = dict(np.load(root / "shared/local.npz"))
    np.savez(root / "shared/local.npz", **local | {"ts": local["ts"] / 20})  # 一窗約 50 毫秒
    export_fleet(root)
    want = simulation(root)
    models, stop = str(root / "handed-over"), root / "stop"
    c = {"data": f"{root}/fleet/cars/car1", "models": models, "until": str(stop)}
    (root / "detector.yaml").write_text(yaml.safe_dump(c | {"out": f"{root}/detector"}))
    line = [sys.executable, "-m", "canfl.car.detector", "run", "--config", f"{root}/detector.yaml"]
    watcher = subprocess.Popen(line, env=ENV)
    try:
        codes, code, _ = run_programs(root, "live", more={"car1": {"models": models}})
        stop.touch()
        assert (codes, code, watcher.wait(60)) == ([0, 0, 0], 0, 0)
    finally:
        watcher.kill()
    same_models(root / "live", want)
    result = detector_report.report(root / "detector", root / "live-car1.jsonl", 106)
    versions = [s["version"] for s in result["new_models"]]
    assert versions == sorted(set(versions)) and versions[-1] == ROUNDS
    assert result["phases"]["all"]["windows"] > 0 and 40 < result["period_ms"] < 60
