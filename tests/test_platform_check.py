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
