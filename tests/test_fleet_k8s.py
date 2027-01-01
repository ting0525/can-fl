"""K8s（5.2）：設定檔裡每台車的 Pod 只看得到自己的資料，伺服器看不到任何一台車的窗；
跑的時候有一個 Pod 出事就停，不會一直等。叢集是假的。"""

import json
import subprocess
import sys

import k8s_run
import pytest
import yaml

from canfl.events import usage
from canfl.fl.coordinator import RunConfig
from canfl.fleet import k8s

CARS = ("car1_road_A", "car2_road_B", "car5_bench_other")
SETTINGS = {"run": "D-s0", "pack": "K-all", "seed": 2, "rounds": 60, "scores_from": 50}


def make(root, cars=CARS, **settings):
    (root / "fleet").mkdir(exist_ok=True)
    (root / "fleet/fleet.json").write_text(json.dumps({"cars": dict.fromkeys(cars, {})}))
    (root / "run.yaml").write_text(yaml.safe_dump(SETTINGS | settings))
    line = ["--config", root / "run.yaml", "--image", "can-fl:abc"]
    k8s.main([str(x) for x in (*line, "--fleet", root / "fleet", "--out", root / "out")])


@pytest.fixture
def made(tmp_path):
    make(tmp_path)
    return tmp_path, list(yaml.safe_load_all((tmp_path / "out/k8s.yaml").read_text()))


def jobs(objects):
    return {o["metadata"]["labels"]["program"]: o for o in objects if o["kind"] == "Job"}


def container(job):
    (one,) = job["spec"]["template"]["spec"]["containers"]
    return one


def test_one_server_and_one_job_per_car(made):
    _, objects = made
    assert set(jobs(objects)) == {"server", "car1-road-a", "car2-road-b", "car5-bench-other"}
    for job in jobs(objects).values():
        spec = job["spec"]["template"]["spec"]
        assert (job["spec"]["backoffLimit"], spec["restartPolicy"]) == (0, "Never")
        resources = container(job)["resources"]
        assert resources["limits"] == resources["requests"] and resources["limits"]["cpu"] == "1"
        assert spec["securityContext"]["runAsUser"] == made[0].stat().st_uid


def test_a_pod_sees_only_what_it_needs(made):
    root, objects = made
    for name, job in jobs(objects).items():
        mounts = {m["mountPath"]: m for m in container(job)["volumeMounts"]}
        seen = sorted(m["subPath"] for m in mounts.values() if m["name"] == "fleet")
        if name == "server":
            assert seen == ["fleet.json", "init", "packs"]
        else:
            car = next(c for c in CARS if k8s.dns_name(c) == name)
            assert seen == [f"cars/{car}"] and mounts["/logs"]["subPath"] == f"logs/{car}"
        assert all(m["readOnly"] for m in mounts.values() if m["name"] != "out")
        for m in mounts.values():  # 沒有先建好的話，會被 K8s 用 root 建，程式就寫不進去
            assert m["name"] != "out" or (root / "out" / m["subPath"]).is_dir()


def test_the_programs_get_the_settings_of_the_run(made):
    _, objects = made
    config = next(o for o in objects if o["kind"] == "ConfigMap")
    files = {k: yaml.safe_load(v) for k, v in config["data"].items()}
    run = files.pop("run.yaml")
    assert run.pop("fleet") == "/fleet" and run.pop("pack") == "K-all"
    assert RunConfig(**run | {"cars": tuple(run["cars"])}).cars == CARS
    service = next(o for o in objects if o["kind"] == "Service")
    labels = jobs(objects)["server"]["spec"]["template"]["metadata"]["labels"]
    assert service["spec"]["selector"].items() <= labels.items()
    for car in CARS:
        mine = files[f"{car}.yaml"]
        assert (mine["car"], mine["run"], mine["seed"], mine["threads"]) == (car, "D-s0", 2, 1)
        assert mine["server"] == f"http://{service['metadata']['name']}:{k8s.PORT}"
    names = [m["subPath"] for j in jobs(objects).values() for m in container(j)["volumeMounts"]]
    assert set(config["data"]) <= set(names)


@pytest.mark.parametrize(
    ("cars", "run", "match"),
    [
        (["car_1", "car-1"], "x", "same name"),
        (["server"], "x", "same name"),  # 伺服器的 Job 也叫這個
        (["run"], "x", "same name"),  # run.yaml 是伺服器的設定檔
        (["car1"], "2-D", "does not accept"),  # Service 的名字要用字母開頭
        (["c" * 60], "D-s0", "does not accept"),  # 最多 63 個字
        (["車一"], "D-s0", "does not accept"),
        (["..car"], "D-s0", "does not accept"),  # 設定檔的鍵不能用 .. 開頭
    ],
)
def test_names_that_kubernetes_refuses_stop_before_anything_is_written(tmp_path, cars, run, match):
    with pytest.raises(ValueError, match=match):
        make(tmp_path, cars, run=run)
    assert not (tmp_path / "out").exists()


def test_an_old_run_is_never_overwritten(made):
    with pytest.raises(FileExistsError):
        make(made[0])


# ---- 看著它跑 ----


def pod(program, phase, restarts=0, uid=None):
    box = {"restartCount": restarts, "imageID": "sha256:1", "state": {}}
    if phase in ("Succeeded", "Failed"):
        box["state"] = {"terminated": {"exitCode": int(phase == "Failed"), "finishedAt": "z"}}
    return {
        "metadata": {
            "name": f"d-s0-{program}",
            "uid": uid or program,
            "labels": {"program": program},
        },
        "spec": {"nodeName": "n"},
        "status": {"phase": phase} | ({} if phase == "Pending" else {"containerStatuses": [box]}),
    }


class Cluster:
    """假的 kubectl：每問一次就給下一個狀態，問完就一直給最後一個。None＝這次沒有回答。

    ``fails``：這個動作會出錯。``old``：上一場還留著的東西。"""

    def __init__(self, *states, fails=None, old=""):
        self.states, self.calls, self.fails, self.old = list(states), [], fails, old

    def __call__(self, *words, check=True):
        self.calls.append(words[0])
        if words[0] == self.fails:
            raise OSError(words[0])
        if words[0] == "logs":
            return f"{words[1]} said"
        if words[0] != "get":
            return ""
        if words[1] == "jobs,pods":
            return self.old
        now = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return "" if now is None else json.dumps({"items": now})


PROGRAMS = ("server", *map(k8s.dns_name, CARS))


def all_in(phase, **other):
    return [pod(p, other.get(p, phase)) for p in PROGRAMS]


def watch(root, cluster, limit_s=100):
    return k8s_run.watch(cluster, root / "out/k8s.yaml", limit_s, wait_s=0)


def test_a_run_ends_when_every_pod_has_succeeded(made):
    root, _ = made
    half = all_in("Running", server="Succeeded")
    cluster = Cluster([], all_in("Pending"), None, all_in("Running"), half, all_in("Succeeded"))
    assert watch(root, cluster) is None
    assert cluster.calls[:2] == ["get", "create"] and cluster.calls[-1] == "delete"
    pods = json.loads((root / "out/pods.json").read_text())
    assert sorted(p["program"] for p in pods) == sorted(PROGRAMS)
    assert {(p["exit_code"], p["restarts"], p["phase"]) for p in pods} == {(0, 0, "Succeeded")}
    assert (root / "out/server.txt").read_text() == "d-s0-server said"


def test_a_run_stops_when_something_is_wrong(made, monkeypatch):
    root, _ = made
    no_code = all_in("Succeeded")
    no_code[0]["status"]["containerStatuses"][0]["state"] = {}  # 說成功，可是沒有結束碼
    for state in (
        all_in("Running", server="Failed"),
        [*all_in("Running"), pod("server", "Running", uid="second")],
        [pod("server", "Running", restarts=1), *all_in("Running")[1:]],
        all_in("Succeeded")[1:],  # 一個 Pod 不見了
        no_code,
    ):
        cluster = Cluster(all_in("Running"), state)
        assert "失敗、重開或不見" in watch(root, cluster) and cluster.calls[-1] == "delete"
    assert "超過" in watch(root, Cluster(all_in("Running")), limit_s=-1)
    monkeypatch.setattr(k8s_run, "memory_left", lambda: 6.9)
    why = k8s_run.watch(Cluster(all_in("Running")), root / "out/k8s.yaml", 100, 7, wait_s=0)
    assert "剩不到 7" in why
    monkeypatch.setattr(k8s_run, "START_S", -1)
    assert "沒有回答" in watch(root, Cluster(None))
    server = pod("server", "Pending")
    server["status"]["conditions"] = [{"status": "False", "message": "Insufficient memory"}]
    assert "還沒起來：['server']" in watch(root, Cluster([server, *all_in("Running")[1:]]))
    assert "Insufficient memory" in (root / "out/pods.json").read_text()


def test_nothing_is_left_behind(made):
    root, _ = made
    for step in ("create", "logs"):  # 建到一半、或抓不到印出來的字，都還是要刪
        cluster = Cluster(all_in("Running", server="Failed"), fails=step)
        with pytest.raises(OSError, match=step):
            watch(root, cluster)
        assert cluster.calls[-1] == "delete"
    cluster = Cluster(all_in("Running"), old="pod/x")
    assert "上一場" in watch(root, cluster) and cluster.calls == ["get"]


def test_usage_does_not_inherit_the_memory_of_the_parent():
    """4.4-1 找到的：大程式開小程式，``ru_maxrss`` 會記成大程式的用量。"""
    big = bytearray(400 * 2**20)
    line = "from canfl.events import usage; print(usage()['max_rss_mib'])"
    done = subprocess.run([sys.executable, "-c", line], capture_output=True, text=True, check=True)
    assert len(big) and float(done.stdout) < 200


def test_usage_inside_a_container(tmp_path):
    """容器的記憶體、CPU 和網路；在一般的機器上沒有這些檔，就不寫。"""
    net = tmp_path / "dev"
    row = "{}: " + " ".join(["{}"] * 8) + " {}" + " 0" * 7 + "\n"
    net.write_text(
        "a\nb\n" + row.format("lo", *[9] * 9) + row.format("eth0", 2**20, *[0] * 7, 2**21)
    )
    assert set(usage(tmp_path, net)) == {"cpu_s", "max_rss_mib"}
    (tmp_path / "memory.peak").write_text(f"{3 * 2**20}\n")
    (tmp_path / "cpu.stat").write_text("usage_usec 1500000\nuser_usec 1\n")
    used = usage(tmp_path, net)
    assert (used["pod_peak_mib"], used["pod_cpu_s"]) == (3, 1.5)
    assert (used["pod_received_mib"], used["pod_sent_mib"]) == (1, 2)
