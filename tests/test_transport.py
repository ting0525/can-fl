"""傳輸層：記憶體版和 HTTP 版通過同一組測試；伺服器不在時丟 ConnectionError。"""

import json
import socket
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from canfl.fl.coordinator import Coordinator, RunConfig
from canfl.fl.faulty import FaultyCoordinator
from canfl.fl.server import Server
from canfl.fl.store import Store
from canfl.transport.http import HttpTransport
from canfl.transport.memory import MemoryTransport
from canfl.types import from_npz, sha256, to_npz

CARS = ("car1", "car2")


def coordinator(tmp_path, **settings):
    config = RunConfig(run="test", cars=CARS, **{"rounds": 2} | settings)
    return Coordinator(config, Store(tmp_path / "run"), {"w": np.zeros(3, np.float32)})


@pytest.fixture(params=["memory", "http"])
def link(request, tmp_path):
    """(transport, coordinator)"""
    (tmp_path / "pack.npz").write_bytes(b"the pack")
    server, packs = coordinator(tmp_path), {"K-all": tmp_path / "pack.npz"}
    if request.param == "memory":
        yield MemoryTransport(server, packs), server
    else:
        with Server(server, packs) as http:
            yield HttpTransport(http.url, timeout=5), server


def hello(car, version=None):
    return {"car": car, "run": "test", "seed": 0, "in_use_version": version}


def update(car, value, round_=0, held=1):
    meta = {"car": car, "run": "test", "seed": 0, "round": round_, "base_version": round_}
    return to_npz({"w": np.full(3, value, np.float32)}, meta | {"n_held": held})


def wait_for(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_two_cars_finish_a_round(link):
    transport, server = link
    assert transport.heartbeat(hello("car1"))["status"] == "waiting"
    state = transport.heartbeat(hello("car2"))
    content = transport.download(state["model"]["url"])
    assert sha256(content) == state["model"]["sha256"]
    assert from_npz(content)[1] == {"version": 0}
    assert transport.download("/packs/K-all") == b"the pack"
    assert transport.upload(update("car1", 1)) == {"accepted": True, "reason": "ok"}
    assert transport.upload(update("car1", 1)) == {"accepted": False, "reason": "duplicate"}
    assert transport.upload(update("car2", 4, held=2)) == {"accepted": True, "reason": "ok"}
    state = transport.heartbeat(hello("car1"))
    assert (state["round"], state["version"]) == (1, 1)
    np.testing.assert_allclose(from_npz(transport.download("/models/1"))[0]["w"], 3)
    transport.alert({"car": "car1", "score": 9.5})
    assert '"score": 9.5' in (server.store.root / "coordinator.jsonl").read_text("utf-8")


@pytest.mark.parametrize("path", ["/models/9", "/models/../config.json", "/packs/x", "/", "/x"])
def test_only_models_and_packs_can_be_read(link, path):
    with pytest.raises(ConnectionError, match="ot found|ot Found"):
        link[0].download(path)
    assert link[1].broken is None


def test_a_server_that_is_gone_is_a_connection_error(tmp_path):
    with Server(coordinator(tmp_path)) as http:
        transport = HttpTransport(http.url, timeout=2)
        transport.heartbeat(hello("car1"))
    calls = (
        lambda: transport.heartbeat(hello("car1")),
        lambda: transport.upload(update("car1", 1)),
        lambda: transport.download("/models/0"),
        lambda: transport.alert({"car": "car1"}),
    )
    for call in calls:
        with pytest.raises(ConnectionError):
            call()


def test_bad_requests_do_not_stop_the_server(tmp_path):
    bad = (b"{", b"{}", b"[1]", b'{"car": ["x"]}')
    with Server(coordinator(tmp_path)) as http:
        for path, body in (*(("/heartbeat", b) for b in bad), ("/x", b"1")):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(http.url + path, data=body, timeout=5)
            assert error.value.code in (400, 404)
        assert HttpTransport(http.url).upload(b"garbage")["reason"] == "invalid"
        state = json.loads(urllib.request.urlopen(http.url + "/state", timeout=5).read())
        assert state["status"] == "waiting" and http.failure is None


def test_rounds_pass_while_no_car_is_talking(tmp_path):
    """整個車隊一起離線的輪次也要自己關掉（正式排程的種子 2 就有兩輪）。"""
    server = coordinator(tmp_path, deadline_s=0.3, heartbeat_s=5, rounds=3)
    everyone = {"rounds": 3, "offline": {c: [1] for c in CARS}, "late": {c: [] for c in CARS}}
    with Server(FaultyCoordinator(server, everyone), tick_s=0.02) as http:
        transport = HttpTransport(http.url)
        for car in CARS:
            transport.heartbeat(hello(car))
        transport.upload(update("car1", 1))
        wait_for(lambda: server.round == 1)
        with pytest.raises(ConnectionError):  # 線斷掉，連錯誤碼都沒有
            transport.heartbeat(hello("car1"))
        wait_for(lambda: server.round == 2)
        assert transport.heartbeat(hello("car1"))["round"] == 2
        wait_for(lambda: server.status == "finished")
    assert server.version == 1 and http.failure is None


def test_a_late_upload_is_sent_only_once(tmp_path):
    """扣住的時間比一般呼叫的逾時還長，車端也要等，不要重送。"""
    server = coordinator(tmp_path, deadline_s=1.5, heartbeat_s=5, rounds=3)
    plan = {"rounds": 3, "offline": {c: [] for c in CARS}, "late": {"car1": [0], "car2": []}}
    with Server(FaultyCoordinator(server, plan, poll_s=0.02), tick_s=0.02) as http:
        transport = HttpTransport(http.url, timeout=0.5)
        for car in CARS:
            transport.heartbeat(hello(car))
        assert transport.upload(update("car1", 1)) == {"accepted": True, "reason": "ok"}
        assert server.round == 1 and ("car1", 0) in server.updates
    rows = (server.store.root / "coordinator.jsonl").read_text("utf-8").splitlines()
    assert sum('"event": "update"' in r for r in rows) == 1


def test_a_failure_of_the_server_is_visible(tmp_path):
    server = coordinator(tmp_path)
    server.tick = lambda: 1 / 0
    with Server(server, tick_s=0.01) as http:
        wait_for(lambda: http.failure is not None)
    assert isinstance(http.failure, ZeroDivisionError)


def test_a_full_disk_is_visible_and_the_update_does_not_count(tmp_path):
    server = coordinator(tmp_path)

    def full(*_):
        raise OSError("No space left on device")

    with Server(server) as http:
        transport = HttpTransport(http.url)
        for car in CARS:
            transport.heartbeat(hello(car))
        server.store.save_update = full
        with pytest.raises(ConnectionError, match="500"):
            transport.upload(update("car1", 1))
        assert "No space" in str(http.failure) and server.updates == {}


def test_a_published_model_that_is_gone_breaks_the_run(tmp_path):
    server = coordinator(tmp_path)
    with Server(server) as http:
        transport = HttpTransport(http.url)
        for car in CARS:
            transport.heartbeat(hello(car))
        server.store.model_path(0).rename(tmp_path / "elsewhere")
        with pytest.raises(ConnectionError, match="500"):
            transport.download("/models/0")
        assert isinstance(http.failure, FileNotFoundError)
        with pytest.raises(ConnectionError, match="500"):  # 之後什麼都不收
            transport.upload(update("car1", 1))


def test_half_an_upload_gets_no_answer_and_can_be_sent_again(tmp_path):
    """傳到一半斷線：不能回「收到了，但不能用」，不然車子以為交完了，整場永遠等下去。"""
    server = coordinator(tmp_path)
    with Server(server) as http:
        transport = HttpTransport(http.url)
        for car in CARS:
            transport.heartbeat(hello(car))
        content = update("car1", 1)
        head = f"POST /updates HTTP/1.1\r\nHost: x\r\nContent-Length: {len(content)}\r\n\r\n"
        with socket.create_connection(http.http.server_address) as line:
            line.sendall(head.encode() + content[: len(content) // 2])
            line.shutdown(socket.SHUT_WR)
            assert line.recv(100) == b""
        assert server.updates == {} and http.failure is None
        assert transport.upload(content)["reason"] == "ok"
    assert '"reason": "invalid"' not in (server.store.root / "coordinator.jsonl").read_text("utf-8")
