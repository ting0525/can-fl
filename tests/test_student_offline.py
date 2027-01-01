"""4.4-3：斷線實驗的排程、工作清單、打分和報表，全部用假資料。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import student_federated as fed
import student_offline as off
import student_retest_eval as retest
import torch
from test_student_federated import CARS, fake_scores, fake_windows, save_scores

from canfl.fleet import faults
from canfl.student import fm_fed
from canfl.types import to_npz


def plan_of(seed):
    return json.loads(off.plan_file(seed).read_text("utf-8"))


def test_the_registered_plans_follow_from_the_rule():
    """存好的排程要跟產生的一模一樣；第一份「有車在第 51 輪離線」的給種子 0。"""
    assert off.WARM == fm_fed.WARM and off.ROUNDS == fm_fed.ROUNDS
    chosen = off.choose(CARS)
    for seed, plan in {**chosen, None: off.short_plan(CARS)}.items():
        assert off.plan_file(seed).read_text("utf-8") == off.plan_text(plan)
        assert plan_of(seed) == plan and list(plan["offline"]) == list(CARS)
    numbers = [chosen[s]["seed"] for s in off.SEEDS]
    assert numbers == list(range(numbers[0], numbers[0] + 5))
    assert any(50 in gone for gone in chosen[0]["offline"].values())
    for earlier in range(numbers[0]):
        assert not off.misses_the_start(faults.stretches(CARS, 60, earlier))
    never_back = {"offline": {"a": list(range(50, 60)), "b": [3]}}
    assert not off.misses_the_start(never_back)  # 錯過了、可是到最後都沒有連回來，不算
    assert off.misses_the_start({"offline": {"a": [49, 50], "b": [3]}})
    assert all(len(x) == 18 for p in chosen.values() for x in p["offline"].values())


def test_the_trial_plan_has_the_hard_cases():
    came = faults.arrived(plan_of(None))
    assert [] in came and len(came) == off.SHORT[0]
    assert any(off.SHORT[1] in x for x in plan_of(None)["offline"].values())


def test_jobs(capsys):
    off.main(["jobs"])
    lines = [x.split("\t") for x in capsys.readouterr().out.splitlines()]
    assert len(lines) == 10 and [len(x) for x in lines] == [2, 3] * 5
    for s in off.SEEDS:
        train, test = lines[2 * s], lines[2 * s + 1]
        assert test[1] == f"after={train[0]}" and train[0] == f"D-offline-s{s}"
        assert f"--offline docs/steps/4.4-3-offline-s{s}.json" in train[1]
        assert f"--group D --seed {s} " in train[1] and "--s" + "moke" not in train[1]
        assert train[1].endswith(f"{off.ROOT}/runs/D-offline-s{s}")
        assert test[2].endswith(f"score --seed {s} --out {off.RUNS / off.ROOT}/mock/s{s}")
    off.main(["jobs", "--smoke"])
    train, test = capsys.readouterr().out.splitlines()
    assert "4.4-3-offline-smoke.json" in train and train.endswith("--smoke --short 6 3 0.01")
    assert f"{off.ROOT}-smoke/mock/s0 --smoke" in test


SIZES = dict(zip(CARS, (20788, 25921, 20793, 29013, 16098), strict=True))


def settings_of(seed):
    """甲（2.3-25 的 D）的設定檔，丙要跟它每一項都一樣。"""
    about = {"group": "D", "seed": seed, "smoke": False, "commit": "b" * 40, "cars": SIZES}
    about |= {"rounds": 60, "score_from_round": 51, "share_per_round": 0.3, "pack": "K"}
    about |= {"steps_per_round": {c: fm_fed.steps_per_round(n) for c, n in SIZES.items()}}
    return about | {"local_uid_sha256": "a", "pack_uid_sha256": "b"}


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """五次練完的資料夾和甲的，權重是假的：斷線以前的輪次兩邊一樣。"""
    monkeypatch.setattr(off, "RUNS", tmp_path)
    for s in off.SEEDS:
        folder = tmp_path / off.ROOT / "runs" / off.run_name(s)
        config = settings_of(s)
        for path, more in (
            (off.without_cuts(s), {}),
            (folder, {"commit": "a" * 40, "offline": plan_of(s), "short": None}),
        ):
            (path / "rounds").mkdir(parents=True)
            (path / "config.json").write_text(json.dumps(config | more))
            (path / "metrics.json").write_text("{}")
            first = min(min(gone) for gone in plan_of(s)["offline"].values())
            for r in range(1, 61):
                other = 0.5 if path is folder and r > first else 0.0
                weights = {"round": torch.tensor([s, r]), "w": torch.tensor([other])}
                torch.save(weights, path / f"rounds/{r:02d}.pt")
    return tmp_path / off.ROOT / "runs"


def test_models_that_do_not_fit_the_registration_are_refused(trained):
    folder = trained / off.run_name(1)
    found = off.models(folder, 1)
    assert len(found) == 60 and [x["head"] for x in found.values()] == [False] * 50 + [True] * 10
    good = (folder / "config.json").read_text()
    for change in (
        {"offline": plan_of(2)},
        {"offline": None},
        {"rounds": 4},
        {"smoke": True},
        {"commit": "?"},
        {"share_per_round": 0.2},
        {"local_uid_sha256": "other"},
        {"something": "new"},
    ):
        (folder / "config.json").write_text(json.dumps(json.loads(good) | change))
        with pytest.raises(SystemExit, match="跟甲或登記的不一樣"):
            off.models(folder, 1)
    (folder / "metrics.json").unlink()
    with pytest.raises(SystemExit, match="沒有練完"):
        off.models(folder, 1)


def test_the_trial_run_has_its_own_settings(trained):
    folder = trained / off.run_name(0)
    config = settings_of(0) | {"smoke": True, "offline": plan_of(None), "short": ["6", "3", "0.01"]}
    config |= {"rounds": 6, "score_from_round": 4, "share_per_round": 0.01}
    config["steps_per_round"] = {c: fm_fed.steps_per_round(n, share=0.01) for c, n in SIZES.items()}
    (folder / "config.json").write_text(json.dumps(config))
    found = off.models(folder, 0, smoke=True)
    assert [x["head"] for x in found.values()] == [False] * 3 + [True] * 3


def test_before_the_first_cut_both_groups_are_the_same(trained, tmp_path, capsys):
    off.main(["start", "--out", str(tmp_path / "start")])
    found = json.loads((tmp_path / "start/start.json").read_text())
    assert {s: len(x) for s, x in found.items()} == {"0": 2, "1": 6, "2": 1, "3": 1, "4": 3}
    assert all(gap == 0 for x in found.values() for gap in x.values())
    path = trained / off.run_name(3) / "rounds/01.pt"
    torch.save(torch.load(path) | {"w": torch.tensor([1e-3])}, path)
    off.main(["start", "--out", str(tmp_path / "again")])
    found = json.loads((tmp_path / "again/start.json").read_text())
    assert found["3"]["1"] == pytest.approx(1e-3) and found["2"]["1"] == 0


def test_the_head_is_used_only_after_somebody_taught_it():
    plan = {
        "rounds": 6,
        "cut": "upload",
        "late": {},
        "slow": [],
        "offline": {"a": [3], "b": [3, 4]},
    }
    assert off.learned(plan, 2) == 3  # 編號 2 的那一輪有人交：練完 3 輪就學過了
    assert off.learned(plan, 3) == 5  # 編號 3 沒有人交，要等編號 4


@pytest.fixture
def scored(tmp_path, trained, monkeypatch):
    """甲的正式分數，和丙每一輪的分數：越後面的輪次越好，第 51 輪起才有第二個分數。"""
    w = fake_windows() | {"dev_uid": np.arange(len(fake_windows()["dev_label"]))}
    runs = {}
    for name, (group, seed) in fed.names().items():
        for file in fed.weight_files(name, CARS):
            runs[f"{name}|{file[:-3]}"] = fake_scores(w, 4, seed=seed, head=group != "C")
    save_scores(tmp_path / "fed", runs, w, {})
    formal = {
        s: {"cars": {c: fed.car_metrics(runs[f"D-s{s}|global"], w, c) for c in CARS}}
        for s in off.SEEDS
    }
    (tmp_path / "formal.json").write_text(json.dumps({"groups": {"D": formal}}))
    monkeypatch.setattr(off, "FORMAL", tmp_path / "formal.json")
    saved = {"scores_sha256": {"fed": retest.sha(tmp_path / "fed/scores.json")}}
    (tmp_path / "split.json").write_text(json.dumps(saved))
    monkeypatch.setattr(off, "SPLIT", tmp_path / "split.json")
    seen = []

    def score_weights(weights, head):
        s, r = weights["round"].tolist()
        seen.append((s, r, head))
        return fake_scores(w, off.test_shift(r), seed=s, head=head)

    monkeypatch.setattr(fed, "prepare", lambda: (w, torch, score_weights))
    monkeypatch.setattr(off, "test_shift", lambda r: 4 if r > 50 else 1 + r / 25, raising=False)
    return SimpleNamespace(root=tmp_path, seen=seen)


def score_all(scored, name="mock"):
    for s in off.SEEDS:
        off.main(["score", "--seed", str(s), "--out", str(scored.root / name / f"s{s}")])


def make_report(scored, name="mock", out="report"):
    line = [
        "--scores",
        scored.root / name,
        "--fed",
        scored.root / "fed",
        "--out",
        scored.root / out,
    ]
    off.main(["report", *map(str, line)])
    return json.loads((scored.root / out / "result.json").read_text("utf-8"))


def test_from_the_models_to_the_report(scored, monkeypatch):
    score_all(scored)
    assert len(scored.seen) == 300 and all(head == (r > 50) for _, r, head in scored.seen)
    result = make_report(scored)
    # 最後一輪的假分數跟甲一樣，所以差 0、過
    assert result["judged"]["passed"] and result["judged"]["auroc10"]["mean"] == 0
    assert set(result["final"]) == {"both", "head", "fill"}
    # 每一個離線的輪次一筆：5 個種子 × 5 台車 × (18 − 4 段的第一輪)
    assert len(result["rows"]) == 5 * 5 * 14
    for row in result["rows"]:
        gone = plan_of(row["seed"])["offline"][row["car"]]
        r, old = row["round"] - 1, row["round"] - 1 - row["behind"]
        assert r in gone and old in gone and old - 1 not in gone
        assert set(range(old, r + 1)) <= set(gone)
        want = "before" if r < 51 else "missed" if old < 51 else "after"
        assert row["phase"] == want
    found = result["old_models"]
    assert sum(x["n"] for x in found.values()) == 350
    assert found["before"]["gap"]["auroc10"] < 0 and found["missed"]["gap"]["auroc10"] < -0.001
    text = (scored.root / "report/README.md").read_text("utf-8")
    assert "**判定：過。五個種子的 95% 區間下限是 +0.0000，沒有低於 −0.01。**" in text
    assert "最新版學過了，車上那一版還沒有" in text and "沒有人交的輪次" in text
    with pytest.raises(SystemExit, match="不覆蓋"):
        make_report(scored)

    monkeypatch.setattr(off, "test_shift", lambda r: 1.0)
    score_all(scored, "worse")
    result = make_report(scored, "worse", "report-worse")
    assert not result["judged"]["passed"] and result["judged"]["auroc10"]["mean"] < -0.01
    assert "不能排除" in result["judged"]["verdict"]


def test_the_report_refuses_other_scores(scored):
    score_all(scored)
    path = scored.root / "mock/s2/result.json"
    good = path.read_text()
    for old, new in (('"smoke": false', '"smoke": true'), ('"seed": 2', '"seed": 1')):
        path.write_text(good.replace(old, new))
        with pytest.raises(SystemExit, match="正式打分"):
            make_report(scored)
    path.write_text(good)
    weights = scored.root / off.ROOT / "runs/D-offline-s2/rounds/07.pt"
    old = weights.read_bytes()
    torch.save({"round": torch.tensor([2, 8])}, weights)  # 打分以後權重被換掉
    with pytest.raises(SystemExit, match="打分的權重跟現在的"):
        make_report(scored)
    weights.write_bytes(old)
    formal = off.FORMAL.read_text()
    changed = json.loads(formal)
    changed["groups"]["D"]["4"]["cars"][CARS[1]]["threshold_own"] += 1e-9  # 甲拿到別的分數
    off.FORMAL.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="甲的種子 4、car2_road_B 跟 2.3-25"):
        make_report(scored)
    off.FORMAL.write_text(formal)
    split = off.SPLIT.read_text()
    off.SPLIT.write_text(json.dumps({"scores_sha256": {"fed": "other"}}))
    with pytest.raises(SystemExit, match="不是 2.3-25 的那一份分數"):
        make_report(scored)
    off.SPLIT.write_text(split)
    windows = scored.root / "mock/s2/windows.npz"
    w = dict(np.load(windows))
    w["dev_uid"] = w["dev_uid"][::-1]
    np.savez(windows, **w)
    with pytest.raises(SystemExit, match="用的窗跟 2.3-25"):
        make_report(scored)


def test_the_limit_is_on_the_lower_end_of_the_interval():
    def table(shift):
        wobble = (0, 0.001, -0.001, 0.002, -0.002)
        gaps = [shift + x for x in wobble]
        found = off.G.interval(gaps)
        return off.judge({"both": {"丙-甲": {"auroc10": found}}}) | {"mean": np.mean(gaps)}

    assert table(0)["passed"] and table(-0.005)["passed"]
    assert not table(-0.009)["passed"]  # 平均還在 0.01 以內，可是區間下限不在


def test_spans():
    assert off.spans([4, 5, 6, 9, 11, 12]) == "5–7、10、12–13"


def test_the_last_model_of_the_platform(scored, trained, monkeypatch):
    score_all(scored)
    server = scored.root / "server"
    (server / "models").mkdir(parents=True)
    about = {"local_uid_sha256": "a", "pack_uid_sha256": "b"}
    about |= {"seed": 0, "cars": list(CARS), "held": SIZES, "share": 0.3, "rounds": 60}
    about |= {"scores_from": 50, "pack": {"id": "K"}, "first_round": 0, "faults": plan_of(0)}
    (server / "config.json").write_text(json.dumps(about))
    events = [{"event": "aggregate", "round": r, "new_version": r + 1} for r in range(59)]
    events.append({"event": "aggregate", "round": 59, "new_version": None})  # 最後一輪沒有人交
    (server / "coordinator.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    weights = {"round": np.array([0, 60])}
    (server / "models/v059.npz").write_bytes(to_npz(weights, {"version": 59}))
    line = ["platform", "--platform", server, "--scores", scored.root / "mock", "--out"]
    off.main([*map(str, line), str(scored.root / "one")])
    result = json.loads((scored.root / "one/result.json").read_text())
    assert result["version"] == 59 and result["auroc10_gap"] == 0 and "passed" not in result
    assert result["sha256"] == retest.sha(server / "models/v059.npz")
    about["faults"] = plan_of(1)
    (server / "config.json").write_text(json.dumps(about))
    with pytest.raises(SystemExit, match="斷線的排程"):
        off.main([*map(str, line), str(scored.root / "two")])
