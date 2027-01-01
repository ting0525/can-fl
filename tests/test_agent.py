"""車端代理的規則（docs/interfaces.md 第 5 節），用假協調器和假訓練。"""

import threading
import time

import numpy as np
import pytest

from canfl import events
from canfl.car.agent import Agent
from canfl.events import EventLog
from canfl.fl.coordinator import Coordinator, RunConfig
from canfl.fl.faulty import FaultyCoordinator
from canfl.fl.store import Store
from canfl.fleet import faults
from canfl.transport.memory import MemoryTransport
from canfl.types import TrainConfig, TrainResult, from_npz, sha256, to_npz

MODELS = {v: to_npz({"w": np.full(2, v, np.float32)}, {"version": v}) for v in range(9)}


class FakeServer:
    """照著指定的狀態回答；``down`` 時什麼都連不上。"""

    def __init__(self, **state):
        self.state = {
            "status": "running",
            "round": 0,
            "version": 0,
            "seconds_left": None,
            "pack": None,
            "train": {"share": 0.3, "scores": False},
            "check_version": False,
            "adaptive_work": False,
            "heartbeat_s": 0.01,
        } | state
        self.down, self.uploads, self.downloads, self.damage = False, [], [], 0
        self.beats, self.slow_download_s = [], 0.0

    def _reach(self):
        if self.down:
            raise ConnectionError("down")

    def heartbeat(self, msg):
        self._reach()
        self.beats.append(msg)
        v = self.state["version"]
        return self.state | {
            "model": {"version": v, "url": f"/models/{v}", "sha256": sha256(MODELS[v])}
        }

    def download(self, path):
        self._reach()
        self.downloads.append(path)
        time.sleep(self.slow_download_s)
        if self.damage:
            self.damage -= 1
            return b"half a file"
        return b"pack" if "packs" in path else MODELS[int(path.rsplit("/", 1)[1])]

    def upload(self, data):
        self._reach()
        self.uploads.append(from_npz(data))
        return {"accepted": True, "reason": "ok"}


class FakeTrainer:
    """每次訓練把權重加 1；``gate`` 關著的時候一直練，直到被叫停。"""

    def __init__(self):
        self.calls, self.packs, self.gate = [], [], threading.Event()
        self.gate.set()
        self.seed, self.one_step_s = 0, 0.0

    def step_s(self, config):
        return self.one_step_s

    def use_pack(self, content):
        self.packs.append(content)

    def train(self, weights, round_, config, stop, limit_s):
        self.calls.append((round_, config, limit_s))
        while not self.gate.is_set():
            if stop():
                return None
            time.sleep(0.002)
        value = {k: v + 1 for k, v in weights.items()}
        return TrainResult(value, n_held=5, n_trained=32, done=1.0, train_s=0.1, loss={"a": 1.0})


@pytest.fixture
def car(tmp_path):
    def make(server, background=False, **options):
        log = EventLog(tmp_path / "car.jsonl", src="car1")
        agent = Agent("car1", "test", server, FakeTrainer(), log, background=background, **options)
        agent.events = lambda name: [
            e for e in events.read(tmp_path / "car.jsonl") if e["event"] == name
        ]
        return agent

    return make


def wait_for(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.002)


def test_a_normal_round(car):
    server = FakeServer()
    agent = car(server)
    assert agent.step()
    (weights, meta), *rest = server.uploads
    assert not rest and weights["w"].tolist() == [1, 1]
    who = [meta[k] for k in ("car", "run", "seed", "round", "base_version", "n_held")]
    assert who == ["car1", "test", 0, 0, 0, 5]
    assert agent.step() and len(server.uploads) == 1  # 同一輪不再練
    server.state |= {"round": 1, "version": 1}
    agent.step()
    assert server.uploads[1][0]["w"].tolist() == [2, 2]
    assert server.downloads == ["/models/0", "/models/1"]  # 一個版本只下載一次
    assert [(e["from_version"], e["to_version"]) for e in agent.events("model_switch")] == [
        (None, 0),
        (0, 1),
    ]
    server.state |= {"status": "finished", "version": 2}
    assert not agent.step()
    assert (server.beats[-1]["in_use_version"], server.beats[-1]["done"]) == (2, True)


def test_nothing_happens_before_the_start(car):
    server = FakeServer(status="waiting")
    agent = car(server)
    assert agent.step() and agent.trainer.calls == [] and agent.version == 0


def test_the_pack_is_fetched_once(car):
    server = FakeServer(pack={"id": "K", "url": "/packs/K", "sha256": sha256(b"pack")})
    agent = car(server)
    for r in range(3):
        server.state["round"] = r
        agent.step()
    assert agent.trainer.packs == [b"pack"] and server.downloads.count("/packs/K") == 1


def test_a_damaged_download_is_fetched_again(car):
    server = FakeServer()
    server.damage = 1
    agent = car(server)
    agent.step()
    assert agent.version is None and server.uploads == []
    agent.step()
    assert agent.version == 0 and len(server.uploads) == 1


def test_offline_and_back(car):
    now = [100.0]
    server = FakeServer()
    agent = car(server, clock=lambda: now[0])
    agent.step()
    server.down = True
    for _ in range(3):
        now[0] += 10
        assert agent.step()
    server.down = False
    server.state |= {"round": 4, "version": 4}
    now[0] += 10
    agent.step()
    assert [e["offline_s"] for e in agent.events("reconnect")] == [30.0]
    assert agent.version == 4 and server.uploads[-1][1]["round"] == 4  # 讀一次狀態就跟上


def test_a_car_does_not_wait_for_ever(car):
    now = [0.0]
    server = FakeServer()
    server.down = True
    agent = car(server, clock=lambda: now[0], patience_s=100)
    for _ in range(10):
        assert agent.step()
        now[0] += 11
    with pytest.raises(SystemExit, match="no server"):
        agent.step()


def test_the_upload_waits_for_the_connection(car):
    server = FakeServer()
    agent = car(server, background=True)
    agent.trainer.gate.clear()
    agent.step()
    server.down = True
    agent.trainer.gate.set()
    wait_for(lambda: agent.events("train_done"))
    time.sleep(0.05)
    assert server.uploads == [] and agent.work.busy
    server.down = False
    wait_for(lambda: server.uploads and not agent.work.busy)


def test_with_the_version_check_an_old_round_is_given_up(car):
    server = FakeServer(check_version=True, seconds_left=50)
    agent = car(server, background=True)
    agent.trainer.gate.clear()
    agent.step()
    wait_for(lambda: agent.trainer.calls)
    server.state |= {"round": 1, "version": 1}
    agent.step()
    wait_for(lambda: not agent.work.busy)
    assert agent.events("train_done")[0]["abandoned"] and server.uploads == []
    agent.trainer.gate.set()
    agent.step()
    wait_for(lambda: server.uploads)
    assert server.uploads[0][1]["round"] == 1 and server.uploads[0][0]["w"].tolist() == [2, 2]


def test_an_upload_that_nobody_needs_any_more_is_given_up_and_noted(car):
    """練好了送不出去，連回來已經是別的輪次：自己丟掉，紀錄看得到（4.4-3 的對帳要用）。"""
    server = FakeServer(check_version=True, seconds_left=50)
    upload = server.upload

    def line_is_cut_in_round_0(data):
        if from_npz(data)[1]["round"] == 0:
            raise ConnectionError("down")
        return upload(data)

    server.upload = line_is_cut_in_round_0
    agent = car(server, background=True)
    agent.step()
    wait_for(lambda: agent.events("train_done"))
    assert agent.work.busy and agent.events("upload_given_up") == []
    server.state |= {"round": 3, "version": 2}
    agent.step()
    wait_for(lambda: agent.events("upload_given_up"))
    wait_for(lambda: agent.step() and server.uploads)
    assert [meta["round"] for _, meta in server.uploads] == [3]
    assert [e["round"] for e in agent.events("upload_given_up")] == [0]
    wait_for(lambda: agent.events("upload"))
    assert [e["round"] for e in agent.events("upload")] == [3]


def test_without_the_check_an_old_round_is_finished_and_sent(car):
    server = FakeServer(seconds_left=50)
    agent = car(server, background=True)
    agent.trainer.gate.clear()
    agent.step()
    wait_for(lambda: agent.trainer.calls)
    server.state |= {"round": 1, "version": 1}
    agent.step()
    assert len(agent.trainer.calls) == 1  # 還在練第 0 輪
    agent.trainer.gate.set()
    wait_for(lambda: server.uploads and not agent.work.busy)
    agent.step()
    wait_for(lambda: len(server.uploads) == 2)
    assert [m["round"] for _, m in server.uploads] == [0, 1]


def test_slow_cars_get_a_time_limit(car):
    now = [0.0]
    server = FakeServer(adaptive_work=True, check_version=True, seconds_left=30.0)
    agent = car(server, reserve_s=4.0, clock=lambda: now[0])
    download = server.download

    def slow(path):
        now[0] += 6.0  # 下載花掉的時間也要扣
        return download(path)

    server.download = slow
    agent.step()
    assert agent.trainer.calls == [(0, TrainConfig(0.3, False), 20.0)]
    server.state |= {"round": 1, "seconds_left": 3.0}
    agent.step()
    assert len(agent.trainer.calls) == 1  # 扣掉上傳就沒有時間了：這一輪不練
    agent.trainer.one_step_s = 2.0
    server.state |= {"round": 2, "seconds_left": 5.0}
    agent.step()
    assert len(agent.trainer.calls) == 1  # 剩 1 秒，一步要 2 秒
    server.state |= {"round": 3, "seconds_left": 7.0}
    agent.step()
    assert agent.trainer.calls[-1] == (3, TrainConfig(0.3, False), 3.0)


def test_old_news_is_not_acted_upon(car):
    """下載的時候狀態又變了：不能照舊的狀態開始訓練。"""
    server = FakeServer()
    agent = car(server)
    download = server.download

    def slow(path):
        content = download(path)
        server.state |= {"status": "finished"}
        agent.beat()  # 心跳執行緒在下載的時候拿到新的狀態
        return content

    server.download = slow
    assert agent.step() and agent.trainer.calls == []
    assert not agent.react() and server.uploads == []


def test_no_work_starts_from_news_of_a_round_that_is_over(car):
    """收到狀態以後就斷線，那一輪已經過了：不拿舊的狀態去下載，載到一半過了也不開始練。"""
    server, now = FakeServer(check_version=True, seconds_left=50), [100.0]
    agent = car(server, clock=lambda: now[0])
    agent.beat()
    now[0] += 51
    assert agent.react() and agent.version is None and server.downloads == []
    now[0] -= 2
    normal = server.download

    def slow(path):
        now[0] += 5
        return normal(path)

    server.download = slow
    assert agent.react() and agent.version == 0 and agent.trainer.calls == []
    now[0] -= 5  # 還沒過的話就照常開始
    assert agent.react() and [c[0] for c in agent.trainer.calls] == [0]


def test_old_work_stops_even_when_the_new_model_cannot_be_fetched(car):
    server = FakeServer(check_version=True, seconds_left=50)
    agent = car(server, background=True)
    agent.trainer.gate.clear()
    agent.step()
    wait_for(lambda: agent.trainer.calls)
    server.state |= {"round": 1, "version": 1}
    server.damage = 99
    agent.step()
    wait_for(lambda: not agent.work.busy)
    assert agent.version == 0 and agent.events("train_done")[0]["abandoned"]


def test_an_error_of_the_last_heartbeat_is_not_lost(car):
    server = FakeServer(status="finished")
    agent = car(server, background=True)
    good, said = server.heartbeat, []

    def heartbeat(msg):
        said.append(msg)
        if msg.get("done"):
            agent.failure = ValueError("heartbeat")  # 另一條執行緒在同一刻出錯
        return good(msg)

    server.heartbeat = heartbeat
    with pytest.raises(RuntimeError, match="background thread"):
        agent.run()
    assert said[-1]["done"]


@pytest.mark.parametrize("gap, heard", [(60, True), (1000, False)])
def test_the_goodbye_waits_for_the_line_but_not_for_ever(car, gap, heard):
    """拿到最後一版以後才斷線：一分鐘內恢復就說得到；伺服器真的不見了，車子也會結束。"""
    server = FakeServer(status="finished", heartbeat_s=2)
    agent = car(server)
    now, good = [0.0], server.heartbeat
    agent.clock, agent.sleep = lambda: now[0], lambda s: now.__setitem__(0, now[0] + s)

    def heartbeat(msg):
        if msg.get("done") and now[0] < gap:
            raise ConnectionError("gone")
        return good(msg)

    server.heartbeat = heartbeat
    assert not agent.step()
    assert server.beats[-1].get("done", False) is heard and now[0] <= 125


@pytest.mark.parametrize("reason", ["invalid", "unknown_car"])
def test_an_update_the_server_cannot_use_stops_the_car(car, reason):
    """不能安靜地等下一輪：等全部到齊的時候，這一輪永遠不會結束。"""
    server = FakeServer()
    server.upload = lambda _: {"accepted": False, "reason": reason}
    with pytest.raises(RuntimeError, match=reason):
        car(server).step()
    agent = car(server, background=True)
    agent.step()
    wait_for(lambda: agent.failure is not None)
    with pytest.raises(RuntimeError, match="background thread"):
        agent.react()


def test_an_error_in_the_training_is_not_lost(car):
    agent = car(FakeServer(), background=True)
    agent.trainer.train = lambda *_: 1 / 0
    agent.step()
    wait_for(lambda: agent.failure is not None)
    with pytest.raises(RuntimeError, match="background thread"):
        agent.step()


def test_the_end_waits_for_the_last_upload_and_its_error(car):
    server = FakeServer()
    agent = car(server, background=True)
    started, hang = threading.Event(), threading.Event()

    def upload(data):
        started.set()
        hang.wait(5)
        raise OSError("last upload failed")

    server.upload = upload
    agent.step()
    assert started.wait(5)
    server.state["status"] = "finished"
    threading.Timer(0.2, hang.set).start()
    with pytest.raises(RuntimeError, match="background thread") as error:
        agent.step()
    assert "last upload failed" in str(error.value.__cause__)


def test_heartbeats_go_on_during_a_slow_download(car):
    server = FakeServer()
    server.slow_download_s = 0.5
    agent = car(server, background=True)
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()
    wait_for(lambda: server.downloads)
    before = len(server.beats)
    time.sleep(0.3)
    assert agent.version is None and len(server.beats) - before > 5
    wait_for(lambda: server.uploads)
    server.state["status"] = "finished"
    thread.join(5)
    assert not thread.is_alive()


def test_a_server_of_another_run_is_refused(car):
    server = FakeServer()
    server.heartbeat = lambda msg: {"status": "unknown_car", "run": "another"}
    with pytest.raises(SystemExit, match="another"):
        car(server).step()
    agent = car(server, background=True)
    with pytest.raises(SystemExit, match="another"):
        agent.run()


PLAN_SEED = 18  # 有離線、晚到、晚到以後馬上離線，也有整個車隊一起離線的輪次


def test_the_plan_of_the_next_test_has_the_hard_cases():
    plan = faults.plan(("car1", "car2", "car3"), 12, PLAN_SEED, offline=0.45)
    gone, late = plan["offline"], plan["late"]
    assert any(late.values())
    assert any(r + 1 in gone[c] for c in late for r in late[c])
    assert set.intersection(*(set(v) for v in gone.values()))
    assert any(11 in v for v in gone.values())


@pytest.mark.parametrize("check, adaptive", [(False, False), (True, False), (True, True)])
def test_a_fleet_with_faults_finishes(tmp_path, check, adaptive):
    """三台車、12 輪、照排程斷線和晚到，用真的時間和執行緒跑一次。"""
    cars, rounds = ("car1", "car2", "car3"), 12
    config = RunConfig(
        run="test",
        cars=cars,
        rounds=rounds,
        scores_from=rounds,
        deadline_s=0.5,
        check_version=check,
        adaptive_work=adaptive,
        heartbeat_s=0.02,
    )
    store = Store(tmp_path / "run")
    plan = faults.plan(cars, rounds, PLAN_SEED, offline=0.45)
    start, held = {"w": np.zeros(2, np.float32)}, dict.fromkeys(cars, 5)
    inner = Coordinator(config, store, start, held=held)
    server, agents = FaultyCoordinator(inner, plan, poll_s=0.005), []
    for car in cars:
        log = EventLog(tmp_path / f"{car}.jsonl", src=car)
        agents.append(
            Agent(car, "test", MemoryTransport(server), FakeTrainer(), log, reserve_s=0.05)
        )
    done = threading.Event()

    def watch():  # 伺服器自己看時間，像 Server 那樣
        while not done.wait(0.02):
            inner.tick()

    threads = [threading.Thread(target=a.run, daemon=True) for a in agents]
    for t in (*threads, threading.Thread(target=watch, daemon=True)):
        t.start()
    for t in threads:
        t.join(30)
    done.set()
    assert not any(t.is_alive() for t in threads) and inner.status == "finished"
    assert {a.version for a in agents} == {inner.version} and inner.told == set(cars)
    rows = events.read(store.root / "coordinator.jsonl")
    updates = [e for e in rows if e["event"] == "update"]
    used = [(e["car"], e["base_round"]) for e in updates if e["accepted"]]
    assert used and len(used) == len(set(used))  # 每一份只算一次
    for e in updates:
        if e["accepted"]:
            assert e["round"] not in plan["offline"][e["car"]]
            assert e["base_round"] not in plan["late"][e["car"]] or e["round"] > e["base_round"]
            assert e["round"] == e["base_round"] or not check
    averaged = [
        (car, base)
        for e in rows
        if e["event"] == "aggregate"
        for car, base in zip(e["cars"], e["base_rounds"], strict=True)
    ]
    assert sorted(averaged) == sorted(used)  # 收下的都有平均進去，沒有多也沒有少
    late = {(c, r) for c in cars for r in plan["late"][c]}
    tried = {(e["car"], e["base_round"]) for e in updates}
    assert late & tried, "沒有任何一份晚到，這個測試就沒有測到東西"
