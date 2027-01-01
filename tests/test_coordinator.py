"""伺服器的規則（docs/interfaces.md 第 5 節），一列規則一個測試，用假時鐘和假車。"""

import io

import numpy as np
import pytest

from canfl import events
from canfl.fl.coordinator import Coordinator, RunConfig
from canfl.fl.faulty import FaultyCoordinator
from canfl.fl.store import Store
from canfl.fleet import faults
from canfl.types import from_npz, to_npz

CARS = ("car1", "car2", "car3")
HELD = {"car1": 10, "car2": 20, "car3": 30}


class Clock:
    def __init__(self):
        self.now, self.step = 1000.0, 0.0

    def __call__(self):
        self.now += self.step
        return self.now


def weights(value):
    return {"w": np.full(4, value, np.float32), "n": np.array([7])}


class Team:
    """一台伺服器和三台假車。車不訓練，直接交指定的權重。"""

    def __init__(self, tmp_path, plan=None, **settings):
        self.clock = Clock()
        self.store = Store(tmp_path / "run", self.clock)
        config = RunConfig(run="test", cars=CARS, **{"rounds": 3, "scores_from": 2} | settings)
        pack = {"id": "p", "url": "/packs/p", "sha256": "0"}
        self.server = Coordinator(config, self.store, weights(0), pack, HELD, self.clock)
        if plan is not None:
            self.server = FaultyCoordinator(self.server, plan, sleep=self.wait)

    def wait(self, seconds):
        self.clock.now += seconds

    def hello(self, car, **other):
        msg = {"car": car, "run": "test", "seed": 0, "in_use_version": 0}
        return self.server.heartbeat(msg | other)

    def beat(self, *cars, wait=0.0):
        self.wait(wait)
        return [self.hello(c) for c in cars][-1]

    def file(self, car, value, base=None, **other):
        base = self.server.round if base is None else base
        meta = {"car": car, "run": "test", "seed": 0, "round": base, "n_held": HELD[car]}
        known = base in self.server.versions
        meta["base_version"] = self.server.versions[base] if known else 0
        return to_npz(weights(value), meta | other)

    def give(self, car, value, base=None, **other):
        return self.server.upload(self.file(car, value, base, **other))["reason"]

    def model(self, version=None):
        version = self.server.version if version is None else version
        return from_npz(self.store.model_path(version).read_bytes())[0]["w"][0]

    def log(self, event):
        return [
            e for e in events.read(self.store.root / "coordinator.jsonl") if e["event"] == event
        ]


DEADLINE = {"deadline_s": 60.0}


def test_starts_when_every_car_has_said_hello(tmp_path):
    t = Team(tmp_path)
    assert t.beat("car1", "car2")["status"] == "waiting"
    state = t.beat("car3")
    assert (state["status"], state["round"], state["version"]) == ("running", 0, 0)
    assert state["train"] == {"share": 0.30, "scores": False, "first_round": 0}
    for other in ({"car": "stranger"}, {"run": "another run"}, {"seed": 1}, {"run": None}):
        assert t.server.heartbeat({"car": "car1", "run": "test", "seed": 0} | other) == {
            "status": "unknown_car",
            "run": "test",
        }


def test_the_second_score_counts_only_when_every_part_has_learned_it(tmp_path):
    """第 2 輪加知識包：照常的話第 3 版能用第二個分數；平均裡混到一筆舊的更新就不能。"""
    for name, late in (("whole", None), ("mixed", 1)):
        t = Team(tmp_path / name, rounds=4, **DEADLINE)
        t.beat(*CARS)
        for _ in range(2):
            for car in CARS:
                t.give(car, 1)
        assert t.beat("car1")["round"] == 2 and not t.server.model["scores"]
        for car in CARS[:2]:
            t.give(car, 1)
        if late is not None:
            t.server.taken.discard(("car3", late))
            assert t.give("car3", 1, base=late) == "ok"
        t.wait(61)
        state = t.beat(*CARS)
        assert state["version"] == 3 and state["model"]["scores"] is (late is None)


def test_a_run_can_go_on_from_a_later_model(tmp_path):
    t = Team(tmp_path, rounds=4, first_round=2)
    state = t.beat(*CARS)
    assert (state["round"], state["version"], state["train"]["first_round"]) == (2, 2, 2)
    assert t.give("car1", 1, base=0) == "invalid"  # 這一場沒有第 0 輪
    for _ in range(2):
        for car in CARS:
            assert t.give(car, 5) == "ok"
    state = t.beat("car1")
    assert (state["status"], state["version"]) == ("finished", 4) and t.model() == 5
    assert [e["round"] for e in t.log("aggregate")] == [2, 3]
    for wrong in ({"first_round": 3}, {"first_round": -1}, {"rounds": 2, "first_round": 2}):
        with pytest.raises(ValueError):
            RunConfig(run="x", cars=CARS, **{"rounds": 4, "scores_from": 2} | wrong)


def test_updates_before_the_start_are_refused(tmp_path):
    t = Team(tmp_path)
    t.beat("car1")
    assert t.give("car1", 1) == "invalid"
    t.beat("car2", "car3")
    assert [t.give(c, 1) for c in CARS] == ["ok"] * 3


def test_all_cars_must_be_online_together_to_start(tmp_path):
    t = Team(tmp_path)
    t.beat("car1", "car2")
    assert t.beat("car3", wait=7)["status"] == "waiting"  # 另外兩台 7 秒沒消息了
    assert t.beat("car1", "car2")["status"] == "running"


def test_average_is_weighted_by_the_windows_a_car_holds(tmp_path):
    t = Team(tmp_path)
    t.beat(*CARS)
    assert [t.give(c, v) for c, v in zip(CARS, (1, 2, 3), strict=True)] == ["ok"] * 3
    state = t.beat("car1")
    assert (state["round"], state["version"]) == (1, 1)
    assert t.model() == pytest.approx((10 * 1 + 20 * 2 + 30 * 3) / 60)
    assert from_npz(t.store.model_path(1).read_bytes())[0]["n"][0] == 7  # 整數照抄，不平均


def test_scores_start_in_their_round_and_the_run_ends(tmp_path):
    t = Team(tmp_path)
    t.beat(*CARS)
    seen = []
    for _ in range(3):
        seen.append(t.beat("car1")["train"]["scores"])
        for c in CARS:
            t.give(c, 1)
    assert seen == [False, False, True]
    assert t.beat("car1")["status"] == "finished"
    assert t.give("car1", 1, base=2) == "finished"
    assert t.log("run_end")[0]["reason"] == "rounds"
    t.hello("car1", in_use_version=3)
    assert t.server.told == set()  # 伺服器的回答可能在路上不見，車子自己說「知道了」才算
    t.hello("car1", in_use_version=3, done=True)
    assert t.server.told == {"car1"}


def test_waiting_for_everybody_is_stuck_by_one_offline_car(tmp_path):
    t = Team(tmp_path)
    t.beat(*CARS)
    t.give("car1", 1)
    t.give("car2", 1)
    assert t.beat("car1", "car2", wait=10_000)["round"] == 0
    t.give("car3", 1)
    assert t.beat("car1")["round"] == 1


def test_deadline_closes_the_round_with_what_has_arrived(tmp_path):
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    t.give("car1", 1)
    for _ in range(11):
        state = t.beat(*CARS, wait=5)
    assert state["round"] == 0 and state["seconds_left"] == pytest.approx(5)
    assert t.beat("car1", wait=5)["round"] == 1  # 剛好到截止時間就關
    assert t.model() == 1


def test_rounds_with_the_pack_can_have_their_own_deadline(tmp_path):
    t = Team(tmp_path, scores_from=1, deadline_s=60, deadline_scores_s=100)
    t.beat(*CARS)
    assert t.beat(*CARS)["seconds_left"] == 60
    assert t.beat(*CARS, wait=60)["seconds_left"] == 100


def test_a_round_without_updates_keeps_the_version(tmp_path):
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    state = t.beat("car1", wait=61)
    assert (state["round"], state["version"]) == (1, 0)
    assert t.log("aggregate")[0]["new_version"] is None


def test_a_round_ends_early_when_all_online_cars_are_in(tmp_path):
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    t.beat("car1", "car2", wait=5)
    t.give("car1", 1)
    t.give("car2", 1)
    assert t.beat("car1", "car2", wait=0.5)["round"] == 0  # car3 5.5 秒沒消息，還算在線
    assert t.beat("car1", "car2", wait=1)["round"] == 1  # 超過 3 次心跳（6 秒）：離線，不等它
    assert [e["car"] for e in t.log("car_offline")] == ["car3"]
    t.beat("car3")
    assert [e["car"] for e in t.log("car_online")] == [*CARS, "car3"]


def test_a_round_can_wait_for_its_deadline(tmp_path):
    """4.4-3：在線的車都交了也不提早關。"""
    t = Team(tmp_path, **DEADLINE, wait_deadline=True)
    t.beat(*CARS)
    for car in CARS:
        t.give(car, 1)
    assert t.beat(*CARS, wait=59)["round"] == 0
    assert t.beat(*CARS, wait=1)["round"] == 1 and t.model() == 1
    with pytest.raises(ValueError, match="no deadline"):
        Team(tmp_path / "b", wait_deadline=True)


def test_version_check_refuses_an_old_round(tmp_path):
    t = Team(tmp_path, **DEADLINE, check_version=True)
    t.beat(*CARS)
    t.beat(*CARS, wait=60)
    assert t.server.round == 1
    assert t.give("car1", 5, base=0) == "stale"
    assert t.give("car1", 1) == "ok"
    t.beat(*CARS, wait=60)
    assert t.model() == 1


def test_without_the_check_an_old_update_is_averaged_too(tmp_path):
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    t.beat(*CARS, wait=60)
    assert t.give("car1", 5, base=0) == "ok"
    assert t.beat("car2")["round"] == 1  # 舊的那一份不算「這一輪交過了」
    assert t.give("car1", 1) == "ok"
    t.beat(*CARS, wait=60)
    assert t.model() == pytest.approx((10 * 5 + 10 * 1) / 20)
    assert t.log("aggregate")[-1]["base_rounds"] == [0, 1]


def test_second_update_for_the_same_round_is_refused(tmp_path):
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    assert [t.give("car1", 1), t.give("car1", 9)] == ["ok", "duplicate"]
    t.beat(*CARS, wait=60)
    assert t.model() == 1


def test_an_update_counts_once_even_when_it_is_sent_again_rounds_later(tmp_path):
    """伺服器收了，但回覆在路上不見：車子會再送一次，這時可能已經換輪。"""
    t = Team(tmp_path, **DEADLINE)
    t.beat(*CARS)
    first = t.file("car2", 30)
    assert t.server.upload(first)["reason"] == "ok"
    t.give("car1", 0)
    t.give("car3", 0)
    assert t.server.round == 1
    assert t.server.upload(first) == {"accepted": False, "reason": "duplicate"}
    assert [t.give("car1", 5), t.give("car2", 7), t.give("car3", 0)] == ["ok"] * 3
    assert t.model(2) == pytest.approx((10 * 5 + 20 * 7) / 60)
    assert t.server.upload(first)["reason"] == "duplicate"


def test_broken_updates_are_refused(tmp_path):
    t = Team(tmp_path)
    t.beat(*CARS)
    shape = {"w": np.zeros(3, np.float32), "n": np.array([7])}
    _, meta = from_npz(t.file("car1", 1))
    invalid = [
        b"not a file",
        to_npz(shape, meta),
        t.file("car1", np.nan),
        t.file("car1", 1, n_held=0),
        t.file("car1", 1, n_held=999),
        t.file("car1", 1, base=4),
        t.file("car1", 1, base=-1),
        t.file("car1", 1, round=0.0),
        t.file("car1", 1, round=True),
        t.file("car1", 1, base_version=42),
        t.file("car1", 1, base_version=False),
        to_npz(weights(1), {}),
        to_npz(weights(1) | {f"x{i}": np.zeros(1) for i in range(400)}, meta),
    ]
    assert [t.server.upload(x)["reason"] for x in invalid] == ["invalid"] * len(invalid)
    strangers = ({"car": "x"}, {"run": "another run"}, {"seed": 1}, {"seed": False})
    files = [to_npz(weights(1), meta | x) for x in strangers]
    assert [t.server.upload(x)["reason"] for x in files] == ["unknown_car"] * 4
    assert t.server.updates == {} and t.server.taken == set()


def test_a_small_file_that_unpacks_to_a_large_one_is_refused(tmp_path):
    t = Team(tmp_path)
    t.beat(*CARS)
    out = io.BytesIO()
    np.savez_compressed(out, w=np.zeros(2**25, np.float32), meta=np.array("{}"))
    assert len(out.getvalue()) < 2**20
    assert t.server.upload(out.getvalue())["reason"] == "invalid"


@pytest.mark.parametrize("what", ["save_update", "save_model", "log"])
def test_a_full_disk_stops_the_run_for_good(tmp_path, what):
    """寫到一半失敗，不管硬碟後來有沒有好，都不能接著算：同一輪可能會平均兩次。"""
    t = Team(tmp_path)
    t.beat(*CARS)
    t.give("car1", 1)
    t.give("car2", 1)
    good = getattr(t.store, what)

    def broken(*args, **_):
        if what != "log" or args[0] == "aggregate":
            raise OSError("No space left on device")
        return good(*args, **_)

    setattr(t.store, what, broken)
    last = t.file("car3", 1)
    with pytest.raises(OSError, match="No space"):
        t.server.upload(last)
    setattr(t.store, what, good)
    for call in (
        lambda: t.server.upload(last),
        lambda: t.hello("car1"),
        t.server.tick,
        t.server.peek,
    ):
        with pytest.raises(RuntimeError, match="broken"):
            call()
    assert "No space" in str(t.server.broken)
    assert len(list((t.store.root / "models").glob("*.npz"))) <= 2 and t.server.round == 0


def test_order_of_arrival_does_not_change_the_model(tmp_path):
    models = []
    for i, order in enumerate((CARS, CARS[::-1])):
        t = Team(tmp_path / str(i))
        t.beat(*CARS)
        for c in order:
            t.give(c, {"car1": 0.1, "car2": 0.7, "car3": 1.3}[c])
        models.append(t.store.model_path(1).read_bytes())
    assert models[0] == models[1]


def test_a_round_that_is_complete_counts_even_if_the_time_runs_out_meanwhile(tmp_path):
    """五份都收下了，存檔存到超過整場時限：這一輪要算。"""
    t = Team(tmp_path, max_time_s=100)
    t.beat(*CARS)
    t.give("car1", 1)
    t.give("car2", 1)
    last, save = t.file("car3", 1), t.store.save_update
    t.wait(99.999)
    t.store.save_update = lambda *a: (save(*a), t.wait(0.01))
    assert t.server.upload(last)["accepted"]
    assert (t.server.status, t.server.version, t.model()) == ("finished", 1, 1)
    assert (t.log("run_end")[0]["reason"], t.log("run_end")[0]["rounds"]) == ("max_time", 1)


def test_max_time_ends_the_run(tmp_path):
    t = Team(tmp_path / "all", max_time_s=100)
    assert t.beat("car1", "car2")["seconds_left"] is None
    assert t.beat("car3")["seconds_left"] == 100
    t.give("car1", 1)
    assert t.beat("car1", wait=100)["status"] == "finished"
    assert t.log("run_end")[0]["reason"] == "max_time"
    assert t.server.version == 0  # 等全部到齊的組，沒到齊就不平均
    t = Team(tmp_path / "deadline", max_time_s=100, deadline_s=70)
    t.beat(*CARS)
    assert t.beat(*CARS, wait=70)["seconds_left"] == 30  # 整場剩的時間比這一輪短
    t.give("car1", 1)
    assert t.beat("car1", wait=30)["status"] == "finished" and t.model() == 1


@pytest.mark.parametrize(
    "check, adaptive, mode",
    [
        (False, False, None),
        (False, False, 60),
        (True, True, 60),
        (False, True, 60),
        (True, False, 60),
    ],
)
def test_the_five_groups_can_be_switched(tmp_path, check, adaptive, mode):
    t = Team(tmp_path, deadline_s=mode, check_version=check, adaptive_work=adaptive)
    state = t.beat(*CARS)
    assert (state["check_version"], state["adaptive_work"]) == (check, adaptive)
    for _ in range(3):
        for c in CARS:
            assert t.give(c, 1) == "ok"
    assert t.server.status == "finished" and t.server.version == 3


def test_settings_that_make_no_sense_are_refused():
    for bad in (
        {"check_version": True},
        {"deadline_s": 0.0},
        {"rounds": 0},
        {"deadline_scores_s": 9},
    ):
        with pytest.raises(ValueError):
            RunConfig(run="x", cars=CARS, **bad)
    with pytest.raises(ValueError):
        RunConfig(run="x", cars=("a", "a"))


def test_an_old_run_is_never_overwritten(tmp_path):
    Team(tmp_path)
    with pytest.raises(FileExistsError):
        Team(tmp_path)


# ---- 壞掉的網路（模組 5.3） ----


CUT = {"cut": "upload", "slow": []}
RULES = DEADLINE | {"wait_deadline": True, "check_version": True, "rounds": 5, "scores_from": 4}


def plan_of(offline=None, late=None, rounds=3):
    empty = {c: [] for c in CARS}
    return {"rounds": rounds, "offline": empty | (offline or {}), "late": empty | (late or {})}


def test_the_plan_depends_only_on_the_seed():
    cars = [f"car{i}" for i in range(5)]
    one, same, other = (faults.plan(cars, 60, s) for s in (0, 0, 1))
    assert one == same != other
    plans = [faults.plan(cars, 60, s) for s in range(40)]
    for p in plans:
        assert all(not set(p["offline"][c]) & set(p["late"][c]) for c in cars)
        assert len(p["slow"]) == 2 and set(p["slow"]) <= set(cars)
    assert len({tuple(p["slow"]) for p in plans}) > 5
    gone = np.mean([len(p["offline"][c]) for p in plans for c in cars]) / 60
    late = np.mean([len(p["late"][c]) for p in plans for c in cars]) / 60
    assert gone == pytest.approx(0.30, abs=0.02) and late == pytest.approx(0.14, abs=0.02)


def test_an_offline_car_reaches_nothing_and_comes_back(tmp_path):
    t = Team(tmp_path, plan_of({"car1": [0]}), **DEADLINE)
    t.beat(*CARS)  # 還沒開始，沒有故障
    for call in (lambda: t.hello("car1"), lambda: t.give("car1", 1)):
        with pytest.raises(ConnectionError, match="injected"):
            call()
    t.beat("car2", "car3", wait=7)
    assert [t.give("car2", 1), t.give("car3", 1)] == ["ok"] * 2
    assert t.hello("car1")["round"] == 1  # 下一輪就回來了
    assert [(e["kind"], e["car"], e["round"]) for e in t.log("fault")] == [("offline", "car1", 0)]


def test_no_update_slips_into_a_round_in_which_the_car_is_offline(tmp_path):
    """剛好在換輪的那一刻送到：要用換輪以後的輪次判斷。"""
    t = Team(tmp_path, plan_of({"car1": [1]}), **DEADLINE)
    t.beat(*CARS)
    old = t.file("car1", 5)
    t.wait(60)
    with pytest.raises(ConnectionError):
        t.server.upload(old)
    assert t.server.round == 1 and t.server.updates == {}


def test_time_that_passes_inside_one_call_does_not_open_a_gap(tmp_path):
    """檢查的時候還沒換輪、收的時候剛好換輪：要嘛算舊的那一輪，要嘛收不到。"""
    outcomes = set()
    for i in range(40):
        t = Team(tmp_path / str(i), plan_of({"car1": [1]}), **DEADLINE)
        t.beat(*CARS)
        file = t.file("car1", 5)
        t.beat(*CARS, wait=59.998)
        t.wait(0.0001 * (i % 20))
        t.clock.step = 0.0001 * (1 + i // 5)  # 從現在起，每看一次時鐘就過一點點時間
        try:
            outcomes.add(t.server.upload(file)["reason"])
        except ConnectionError:
            outcomes.add("offline")
        assert all(e["round"] == 0 for e in t.log("update") if e["accepted"])
    assert outcomes == {"ok", "offline"}  # 兩種都有發生，才算測到換輪的那一刻


@pytest.mark.parametrize("cut", [False, True])
def test_no_heartbeat_hears_of_a_round_in_which_the_car_is_offline(tmp_path, cut):
    """檢查的時候還沒換輪、回答的時候剛好換輪（Codex 找到的）：車子不能因此拿到下一輪的模型。
    ``cut``：這一段的第一輪（編號 1）還沒上傳，下一輪（編號 2）整輪離線。"""
    gone = {"car1": [1, 2]} if cut else {"car1": [1]}
    heard = set()
    for i in range(40):
        plan = plan_of(gone, rounds=5) | (CUT if cut else {})
        t = Team(tmp_path / str(i), plan, **RULES)
        t.beat(*CARS)
        if cut:
            t.beat(*CARS, wait=60)
        t.wait(59.998 + 0.0001 * (i % 20))
        t.clock.step = 0.0001 * (1 + i // 5)  # 從現在起，每看一次時鐘就過一點點時間
        try:
            heard.add(t.hello("car1")["round"])
        except ConnectionError:
            heard.add("offline")
    assert heard == {1 if cut else 0, "offline"}  # 兩種都有發生，才算測到換輪的那一刻


def test_an_update_for_a_future_round_is_refused_at_once(tmp_path):
    t = Team(tmp_path, plan_of(late={"car1": [1]}), **DEADLINE)
    t.beat(*CARS)
    before = t.clock.now
    assert t.give("car1", 1, base=1) == "invalid" and t.clock.now == before


@pytest.mark.parametrize("check, reason", [(True, "stale"), (False, "ok")])
def test_a_late_update_arrives_after_its_round(tmp_path, check, reason):
    t = Team(tmp_path, plan_of(late={"car1": [0]}), **DEADLINE, check_version=check)
    t.beat(*CARS)
    assert t.hello("car1")["round"] == 0  # 心跳照常
    assert t.give("car1", 1) == reason
    assert t.server.round == 1 and (("car1", 0) in t.server.updates) == (not check)
    assert t.log("fault")[0]["held_s"] == pytest.approx(60, abs=0.3)


def test_late_belongs_to_the_update_and_not_to_the_moment(tmp_path):
    """第 1 輪排定晚到。第 0 輪的舊更新在第 1 輪才送，不是它要晚，不能扣住。"""
    t = Team(tmp_path, plan_of(late={"car1": [1]}), **DEADLINE)
    t.beat(*CARS)
    t.beat(*CARS, wait=60)
    assert t.give("car1", 5, base=0) == "ok" and t.server.round == 1
    assert t.give("car1", 1, base=1) == "ok" and t.server.round == 2


def test_late_and_then_offline_fails_and_can_be_sent_again(tmp_path):
    t = Team(tmp_path, plan_of({"car1": [1]}, {"car1": [0]}), **DEADLINE)
    t.beat(*CARS)
    update = t.file("car1", 5)
    with pytest.raises(ConnectionError):
        t.server.upload(update)
    assert t.server.round == 1
    t.beat("car2", wait=60)
    assert t.server.upload(update)["reason"] == "ok" and t.server.round == 2
    assert [(e["kind"], e["round"]) for e in t.log("fault")] == [("late", 0), ("offline", 1)]


def test_a_plan_for_other_cars_or_fewer_rounds_is_refused(tmp_path):
    for i, bad in enumerate((plan_of(rounds=2), {"rounds": 9, "offline": {}, "late": {}})):
        with pytest.raises(ValueError):
            Team(tmp_path / str(i), bad, **DEADLINE)


# ---- 一段一段斷線，第一次上傳才斷（4.4-3） ----


def test_every_car_is_away_for_the_same_number_of_rounds():
    cars = [f"car{i}" for i in range(5)]
    assert faults.stretches(cars, 60, 3) == faults.stretches(cars, 60, 3)
    first, last, lengths = set(), set(), set()
    for seed in range(300):
        for gone in faults.stretches(cars, 60, seed)["offline"].values():
            starts = sorted(faults.first_rounds(gone))
            assert len(gone) == len(set(gone)) == 18 and len(starts) == 4
            assert 0 < min(gone) and max(gone) < 60 and gone == sorted(gone)
            first.add(starts[0]), last.add(max(gone))
            lengths |= {
                len([r for r in gone if a <= r < b])
                for a, b in zip(starts, [*starts[1:], 60], strict=True)
            }
    assert min(first) == 1 and max(last) == 59  # 最早第 2 輪就斷，最晚到結束都沒回來
    assert lengths >= set(range(1, 13)) and max(lengths) <= 15
    for bad in ({"away": 3}, {"away": 57}, {"parts": 0}):
        with pytest.raises(ValueError, match="do not fit"):
            faults.stretches(cars, 60, 0, **bad)


def test_what_follows_from_a_plan():
    plan = plan_of({"car1": [2, 3, 4, 6], "car2": [3], "car3": [3]}, rounds=8) | {"slow": []}
    with pytest.raises(ValueError, match="simulated"):
        faults.work(plan)  # 每一輪一開始就斷的那一種，車子練到哪裡要看時間
    plan["cut"] = "upload"
    assert faults.work(plan)["car1"] == ({2, 6}, {3, 4})
    assert faults.arrived(plan)[2:5] == [["car2", "car3"], [], ["car2", "car3"]]
    assert faults.in_use(plan)["car1"] == [0, 1, 2, 2, 2, 5, 6, 7]
    assert [faults.learned_in(plan, r) for r in (2, 3, 5)] == [2, 4, 5]
    everybody = plan_of({c: [7] for c in CARS}, rounds=8) | {"slow": [], "cut": "upload"}
    assert faults.learned_in(everybody, 7) == 8  # 到最後都沒有人交
    for more in ({"slow": ["car1"]}, {"late": {"car1": [1]}}):
        with pytest.raises(ValueError, match="simulated"):
            faults.by_upload(plan | more)


def test_the_first_upload_cuts_the_line(tmp_path):
    t = Team(tmp_path, plan_of({"car1": [1, 2]}, rounds=5) | CUT, **RULES)
    t.beat(*CARS)
    assert t.give("car1", 1) == "ok"
    t.beat(*CARS, wait=60)
    assert t.hello("car1")["round"] == 1  # 這一段的第一輪：還連得上，拿得到模型
    assert t.hello("car1")["model"]["version"] == 1
    lost = t.file("car1", 50)
    for call in (
        lambda: t.server.upload(lost),
        lambda: t.hello("car1"),
        lambda: t.server.upload(lost),
    ):
        with pytest.raises(ConnectionError, match="injected"):
            call()
    t.give("car2", 2)
    t.beat("car2", "car3", wait=60)
    with pytest.raises(ConnectionError):  # 第二輪一開始就連不上
        t.hello("car1")
    assert t.model() == 2 and t.server.round == 2
    t.give("car2", 3)
    t.beat("car2", "car3", wait=60)
    assert t.hello("car1")["version"] == 3  # 連回來，直接看到最新的
    assert t.server.upload(lost)["reason"] == "stale"  # 沒送到的那一份，伺服器不收
    assert t.give("car1", 4) == "ok"
    found = [(e["car"], e["round"], e["at"]) for e in t.log("fault")]
    assert found == [("car1", 1, "upload"), ("car1", 2, "round")]
    assert [e["cars"] for e in t.log("aggregate")] == [["car1"], ["car2"], ["car2"]]


def test_only_an_update_of_this_round_cuts_the_line(tmp_path):
    """兩段中間只隔一輪：上一段沒送到的舊更新晚一點才送，不能讓下一段提早斷。"""
    t = Team(tmp_path, plan_of({"car1": [1, 3]}, rounds=5) | CUT, **RULES)
    t.beat(*CARS, wait=0)
    t.beat(*CARS, wait=60)
    old = t.file("car1", 50)
    with pytest.raises(ConnectionError):
        t.server.upload(old)
    t.beat("car2", wait=60)
    t.beat("car2", wait=60)
    assert t.server.round == 3
    assert t.server.upload(old)["reason"] == "stale" and t.hello("car1")["round"] == 3
    with pytest.raises(ConnectionError):
        t.give("car1", 1)


def test_an_old_round_is_refused_even_when_the_version_is_still_the_same(tmp_path):
    """上一輪沒有人交，版本沒有變：舊輪次的更新還是要用輪次擋掉，不能只看版本。"""
    t = Team(tmp_path, plan_of({c: [1] for c in CARS}, rounds=5) | CUT, **RULES)
    t.beat(*CARS)
    t.give("car1", 1)
    t.beat(*CARS, wait=60)
    files = {c: t.file(c, 50) for c in CARS}
    for file in files.values():
        with pytest.raises(ConnectionError):
            t.server.upload(file)
    t.wait(60)
    state = t.beat(*CARS)
    assert (state["round"], state["version"]) == (2, 1)  # 第 1 輪沒有人交
    assert t.server.versions[1] == t.server.versions[2] == 1
    assert [t.server.upload(f)["reason"] for f in files.values()] == ["stale"] * 3
    assert [t.give(c, 3) for c in CARS] == ["ok"] * 3
    t.beat(*CARS, wait=60)
    assert t.model() == 3 and t.log("aggregate")[-1]["base_rounds"] == [2, 2, 2]


def test_a_car_that_is_too_slow_to_upload_is_not_cut_at_the_upload(tmp_path):
    """還沒上傳就換輪了：下一輪照排程離線，紀錄裡少了「上傳時斷掉」那一筆，對帳看得出來。"""
    t = Team(tmp_path, plan_of({"car1": [1, 2]}, rounds=5) | CUT, **RULES)
    t.beat(*CARS)
    t.beat(*CARS, wait=60)
    late = t.file("car1", 50)
    t.wait(60)
    with pytest.raises(ConnectionError):
        t.server.upload(late)
    assert [(e["round"], e["at"]) for e in t.log("fault")] == [(2, "round")]


def test_the_end_of_the_run_ends_the_stretch(tmp_path):
    t = Team(tmp_path, plan_of({"car1": [4]}, rounds=5) | CUT, **RULES)
    t.beat(*CARS)
    for _ in range(4):
        t.beat(*CARS, wait=60)
    last = t.file("car1", 50)
    with pytest.raises(ConnectionError):
        t.server.upload(last)
    t.give("car2", 7)
    t.wait(60)
    assert t.hello("car1")["status"] == "finished" and t.model() == 7
    assert t.server.upload(last)["reason"] == "finished"
