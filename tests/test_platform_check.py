"""平台對單機模擬的比對程式（4.4），用假資料：一樣要說過，差一個位元就要說沒過。"""

import json

import numpy as np
import platform_check as check
import pytest
import torch
from test_student_fed import files  # noqa: F401  (a fixture)

from canfl.types import from_npz, to_npz


def whole_check(root, name, *more):
    """整支程式從匯出跑到報表，平台是真的 HTTP 伺服器和三個車端程式。"""
    before = torch.get_num_threads()
    line = (
        f"run --cars {root}/cars.json --shared {root}/shared --calibration {root}/shared/cal.npz "
        f"--pack {root}/pack --share 0.9 --seed 3 --minutes 3 --keep-gib 0 --need-gib 0 "
        f"--out {root}/{name}"
    )
    check.main([*line.split(), *more])
    torch.set_num_threads(before)
    return root / name


@pytest.fixture
def done(files):  # noqa: F811
    return whole_check(files.root, "check")


def test_the_whole_check_passes_and_one_changed_bit_fails(done):
    result = json.loads((done / "result.json").read_text())
    assert result["passed"] and [r["round"] for r in result["rounds"]] == [1, 2, 3, 4]
    assert set(result["peak_mib"]) == {"simulation", "server", "car1", "car2", "car3"}
    assert min(result["peak_mib"].values()) > 10
    assert all(set(v) == {"fill", "pack"} for v in result["seconds_per_step"].values())
    assert "**過**" in (done / "README.md").read_text("utf-8")

    assert json.loads((done / "sim/metrics.json").read_text())["curve"] == {}  # 沒有打成績

    path = done / "platform/server/models/v003.npz"
    good = path.read_bytes()
    weights, meta = from_npz(good)
    name = next(k for k, v in weights.items() if v.dtype == np.float32 and v.size > 1)
    changed = weights[name].copy()
    changed.flat[0] = np.nextafter(changed.flat[0], np.float32(np.inf))
    path.write_bytes(to_npz(weights | {name: changed}, meta))
    line = f"compare --sim {done}/sim --platform {done}/platform/server --rounds 4 --out {done}/"
    with pytest.raises(SystemExit, match="沒過"):
        check.main((line + "again").split())
    rows = json.loads((done / "again/result.json").read_text())["rounds"]
    assert [r["same"] for r in rows] == [True, True, False, True]
    assert rows[2]["different"] == [name] and 0 < rows[2]["max_gap"] < 1e-6

    def refused(match, folder):
        with pytest.raises((SystemExit, FileNotFoundError), match=match):
            check.main((line + folder).split())

    path.write_bytes(to_npz(weights, {"version": 2}))
    refused("不是第 3 版", "wrong-version")
    path.write_bytes(good)
    sim = done / "sim/rounds/02.pt"
    both = torch.load(sim)
    both.pop(name)
    torch.save(both, sim)  # 兩邊都少同一個陣列
    other = done / "platform/server/models/v002.npz"
    weights, meta = from_npz(other.read_bytes())
    weights.pop(name)
    other.write_bytes(to_npz(weights, meta))
    refused("跟初始模型不一樣", "missing-array")
    sim.unlink()
    refused("02.pt", "missing-round")
    config = done / "sim/config.json"
    config.write_text(config.read_text().replace('"seed": 3', '"seed": 4'))
    refused("設定不一樣", "other-seed")


def test_the_simulation_beside_the_platform(files):  # noqa: F811
    """模擬和平台同時跑，結果一樣；模擬失敗的話要停，不能說過。"""
    out = whole_check(files.root, "beside", "--together")
    result = json.loads((out / "result.json").read_text())
    assert result["passed"] and set(result["peak_mib"]) >= {"simulation", "server", "car1"}
    assert result["simulation_s"] >= 1 and result["platform_s"] >= 1
    path = files.root / "shared/dev.npz"  # 只有模擬會讀
    path.unlink()
    with pytest.raises(SystemExit, match="程式失敗 {'simulation': 1}"):
        whole_check(files.root, "broken", "--together")


GONE = {"car1": [1, 2, 5], "car2": [2], "car3": [2, 4, 5]}  # 第 3 輪（編號 2）沒有人交


def events_of(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_the_check_and_the_account_of_a_run_with_cut_lines(files, tmp_path):  # noqa: F811
    """4.4-3：照同一份排程斷線，逐輪比權重、逐車逐輪對帳；紀錄少一筆、錯一筆都要看得出來。"""
    import platform_report

    plan = {"rounds": 6, "cut": "upload", "slow": [], "offline": GONE}
    plan["late"] = {car: [] for car in GONE}
    (files.root / "plan.json").write_text(json.dumps(plan))
    more = f"--rounds 6 --offline {files.root}/plan.json --deadline 6 6 --together"
    out = whole_check(files.root, "cut", *more.split())
    result = json.loads((out / "result.json").read_text())
    assert result["passed"] and [r["version"] for r in result["rounds"]] == [1, 2, 2, 3, 4, 5]
    assert json.loads((out / "platform/server/config.json").read_text())["faults"] == plan

    log = out / "platform/server/coordinator.jsonl"
    cars = [str(p) for p in sorted((out / "platform").glob("car*.jsonl"))]

    def account(name):
        line = ["--server", str(log.parent), "--cars", *cars, "--out", str(tmp_path / name)]
        platform_report.main([*line, "--offline", f"{files.root}/plan.json"])
        return json.loads((tmp_path / name / "result.json").read_text())

    found = account("good")
    assert found["incomplete_rounds"] == found["missing_records"] == []
    assert [found["round_s"][k]["n"] for k in ("fill", "pack")] == [2, 4]
    for car, gone in GONE.items():
        row = found["ledger"][car]
        lost = len([r for r in gone if r - 1 not in gone])
        assert (row["online"], row["lost"]) == (6 - len(gone), lost)
        assert (row["away"], row["wrong"], row["unseen"]) == (len(gone) - lost, [], [])
        assert sum(row["stale"].values()) == lost  # 沒送到的每一份都知道去哪裡了
    # 第 3 輪沒有人交、版本沒變，所以只有 car1（第 2 輪就斷了）連回來的時候要換模型
    back = {car: found["ledger"][car]["back"] for car in GONE}
    assert [(x["round"], x["already"]) for x in back["car1"]] == [(4, False)]
    assert 0 <= back["car1"][0]["since_contact_s"] <= back["car1"][0]["since_open_s"] < 6
    assert back["car2"] == back["car3"] == [{"round": 4, "already": True}]
    assert "**過：跑完，帳對得起來**" in (tmp_path / "good/README.md").read_text("utf-8")

    def broken(path, change, *match):
        """改一份紀錄，對帳要說出哪裡不對、而且用錯誤結束；看完改回來。"""
        good = path.read_text()
        rows = [json.loads(x) for x in good.splitlines()]
        rows = change(rows) or rows
        path.write_text("".join(json.dumps(e) + "\n" for e in rows))
        name = f"broken-{len(list(tmp_path.iterdir()))}"
        if match:
            with pytest.raises(SystemExit, match="沒過"):
                account(name)
        else:
            account(name)
        found = json.loads((tmp_path / name / "result.json").read_text())
        wrong = platform_report.problems(found)
        for text in match:
            assert any(text in x for x in wrong), (text, wrong)
        path.write_text(good)
        return found

    def of(rows, name, **want):
        mine = [e for e in rows if e["event"] == name]
        return [e for e in mine if all(e.get(k) == v for k, v in want.items())]

    def without(name, **want):
        return lambda rows: [e for e in rows if e not in of(rows, name, **want)]

    def changed(name, new, **want):
        return lambda rows: of(rows, name, **want)[0].update(new)

    car1 = out / "platform/car1.jsonl"
    broken(log, without("fault", car="car1", round=1), "car1 第 2 輪：不是在第一次上傳")
    broken(car1, without("train_done", round=1), "car1 第 2 輪：沒有從這一輪的模型")
    for bad in (
        {"done": 0.5},
        {"n_trained": 0},
        {"base_version": 1},
        {"loss": {}},
        {"train_s": 99},
    ):
        broken(car1, changed("train_done", bad, round=3), "car1 第 4 輪：沒有從這一輪")
    broken(car1, without("pack"), "car1 第 4 輪：沒有從這一輪的模型（和知識包）")
    broken(car1, changed("train_done", {"round": 2}, round=1), "car1 第 3 輪：離線的輪次還有訓練")
    broken(car1, changed("end", {"version": 4}), "car1：結束時是第 [4] 版")
    broken(log, changed("run_end", {"reason": "max_time"}), "結束原因是 max_time")
    broken(car1, without("usage"), "car1 的紀錄不完整")
    twice = {"cars": ["car1", "car1", "car2"], "base_rounds": [3, 4, 4]}
    broken(
        log, changed("aggregate", twice, round=4), "car1 第 4 輪：這一輪的更新沒有", "第 5 輪算進去"
    )
    stale = {"cars": ["car1", "car2"], "base_rounds": [4, 2]}
    broken(log, changed("aggregate", stale, round=4), "car2 第 3 輪：斷線的輪次有更新被算進去")

    def one_model_too_many(rows):
        """離線的時候多裝了一版，開工前又裝回來：看訓練看不出來，要看裝過哪幾版。"""
        at = next(
            i for i, e in enumerate(rows) if e["event"] == "model_switch" and e["to_version"] == 2
        )
        return [*rows[:at], rows[at] | {"to_version": 1}, *rows[at:]]

    broken(car1, one_model_too_many, "car1：裝過的版本是 [0, 1, 1, 2")

    def too_early(rows):
        """連回來才該拿到的那一版，離線的那一輪就裝好了：裝過的版本和順序都一樣，只有時間不對。"""
        opened = next(e["mono"] for e in of(events_of(log), "round_start", round=2))
        of(rows, "model_switch", to_version=2)[0].update(mono=opened + 0.5)

    broken(car1, too_early, "car1：第 3 輪裝了第 2 版，那時候不該拿到它")

    def lost_without_a_trace(rows):
        return [e for e in rows if not (e["event"] == "update" and e["reason"] == "stale")]

    good = car1.read_text()
    kept = [x for x in good.splitlines() if json.loads(x)["event"] != "upload_given_up"]
    car1.write_text("\n".join(kept) + "\n")
    broken(log, lost_without_a_trace, "car1 第 2 輪：沒送到的那一份更新不知道去哪裡了")
    car1.write_text(good)

    # 兩種不算錯：離線的那一輪車子剛好沒有試著連；收下了但回覆不見，再送一次聽到「重複」
    found = broken(log, without("fault", car="car1", round=2))
    assert found["ledger"]["car1"]["unseen"] == [3]
    for reason in ("duplicate", "finished"):
        again = {"accepted": False, "reason": reason}
        assert broken(car1, changed("upload", again, round=0))["missing_records"] == []
    again = {"event": "upload_given_up"}  # 收下了、回覆不見，還沒再送就換輪了
    assert broken(car1, changed("upload", again, round=0))["missing_records"] == []
    good = log.read_text()  # 少了排程那一筆，或用了別的排程：不能當成沒有斷線的那一種
    log.write_text("".join(x + "\n" for x in good.splitlines() if '"fault_plan"' not in x))
    with pytest.raises(SystemExit, match="不是給的那一份"):
        account("no-plan")
    log.write_text(good.replace('"car2": [2]', '"car2": [3]'))
    with pytest.raises(SystemExit, match="不是給的那一份"):
        account("other-plan")
    log.write_text(good)

    path = out / "sim/config.json"  # 兩邊的排程不一樣就不能比
    config = json.loads(path.read_text())
    config["offline"]["offline"]["car2"] = [3]
    path.write_text(json.dumps(config))
    line = f"compare --sim {out}/sim --platform {log.parent} --rounds 6 --out {out}/again"
    with pytest.raises(SystemExit, match="斷線的排程"):
        check.main(line.split())


def test_a_plan_needs_its_deadlines(tmp_path, capsys):
    with pytest.raises(SystemExit):
        check.main(["run", "--offline", "x.json", "--out", str(tmp_path / "x")])
    assert "要一起給" in capsys.readouterr().err and not (tmp_path / "x").exists()


def test_it_keeps_memory_free_for_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "memory_left", lambda: 14.0)
    with pytest.raises(SystemExit, match="要留 15"):
        check.main(["run", "--out", str(tmp_path / "x")])
    program = check.subprocess.Popen([check.sys.executable, "-c", "import time; time.sleep(60)"])
    with pytest.raises(SystemExit, match="要留 20"):
        check.wait_all({"x": program}, 30, keep_gib=20)
    with pytest.raises(SystemExit, match="還沒跑完"):
        check.wait_all({"x": program}, 0.5)
    (tmp_path / "log").write_text("")
    with pytest.raises(SystemExit, match="沒有啟動"):
        check.server_address(program, tmp_path / "log", 0.3)
    program.kill()


def test_a_program_that_fails_stops_the_check():
    with pytest.raises(SystemExit, match="程式失敗"):
        check.wait_all({"x": check.subprocess.Popen([check.sys.executable, "-c", "1 / 0"])}, 30)


def test_the_report_of_time_and_traffic(done, tmp_path):
    import platform_report

    cars = [str(p) for p in sorted((done / "platform").glob("car*.jsonl"))]
    line = ["--server", str(done / "platform/server"), "--cars", *cars, "--out", f"{tmp_path}/r"]
    platform_report.main(line)
    result = json.loads((tmp_path / "r/result.json").read_text())
    assert (result["rounds"], result["finished"]) == (4, "rounds")
    assert [result["round_s"][k]["n"] for k in ("fill", "pack")] == [2, 2]
    assert result["odd_events"] == {} and result["refused_updates"] == {}
    assert result["incomplete_rounds"] == result["missing_records"] == []
    assert len(result["seconds_of_every_round"]) == 4
    sizes = [p.stat().st_size for p in (done / "platform/server/models").glob("*.npz")]
    sizes += [p.stat().st_size for p in (done / "fleet/packs").glob("*.npz")]
    for car, row in result["cars"].items():
        assert row["fill"]["train_s"]["n"] == row["pack"]["train_s"]["n"] == 2
        assert row["fill"]["s_per_step"] > 0 and row["usage"]["max_rss_mib"] > 50
        assert result["traffic"][car]["down_mib"] == round(sum(sizes) / 2**20, 1)
    assert "| car1 |" in (tmp_path / "r/README.md").read_text("utf-8")

    path = done / "platform/server/coordinator.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first, second, third, last = [e for e in rows if e["event"] == "aggregate"]
    first["base_rounds"].pop()  # 三台車只有兩筆
    second["cars"].pop(), second["base_rounds"].pop()  # 少一台車
    third["base_rounds"][0] = 0  # 一筆舊的更新
    rows.remove(last)  # 少一輪
    path.write_text("".join(json.dumps(e) + "\n" for e in rows))
    platform_report.main([*line[:3], *cars[1:], "--out", f"{tmp_path}/r2"])  # 少一台車的紀錄
    result = json.loads((tmp_path / "r2/result.json").read_text())
    assert result["incomplete_rounds"] == [0, 1, 2, 3] and result["missing_records"] == ["car1"]
