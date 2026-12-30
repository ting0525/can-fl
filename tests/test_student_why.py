"""2.3-20 解釋用的實驗：清單、訓練紀錄的檢查、五個判定，還有從頭到尾跑一次。"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import test_student_mock_exam as helper

from canfl.student import fm_train

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def why():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("student_why")
    finally:
        sys.path.remove(str(SCRIPTS))


def test_models_and_jobs(why, capsys):
    names = why.names()
    assert len(names) == 27 and len(set(why.all_runs().values())) == 30
    assert names["main-dense-nofill-M-s4"] == ("main-dense-nofill", 4)
    assert names["S1+dense-M-s9"] == ("S1+dense", 9) and "S1+dense-M-s4" not in names
    assert why.all_runs()["score-only", 2] == "student-rerun-20261219/seen/s-score-only-s2"
    for _, trained_as, _, _, files in why.TRAIN.values():
        assert trained_as in fm_train.GROUPS and "windows.npz" in files
    why.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 27 and all("--select-scale percentile" in x for x in lines)
    by_name = {x.split("\t")[0]: x for x in lines}
    assert "--group S1+score " in by_name["S1+score-unseen-M-s1"]
    assert "--pack-subset unseen" in by_name["S1+score-unseen-M-s1"]
    assert "--pack-subset matched" in by_name["S1+score-matched-M-s1"]
    assert "--shuffle-targets 2313" in by_name["main-dense-shuffled-M-s0"]
    assert "--feat msg32" in by_name["main-dense-nofill-M-s0"]
    assert "--feat" not in by_name["S1+pool-M-s0"] and "--feat" not in by_name["S1+dense-M-s5"]
    assert all("student-why-20261230/runs/" in x and "--smoke" not in x for x in lines)
    why.main(["jobs", "--smoke"])
    trial = capsys.readouterr().out.splitlines()
    assert len(trial) == 4 and all("--smoke" in x and "demo-runs" in x for x in trial)


def test_expected_settings(why):
    assert why.expected("S1+score-unseen")["pack_subset"] == "unseen"
    assert why.expected("S1+pool") == {
        "group": "S1+pool",
        "feat": None,
        "pack_subset": None,
        "shuffle_targets_seed": None,
        "select_scale": "percentile",
    }
    shuffled = why.expected("main-dense-shuffled")
    assert (shuffled["group"], shuffled["feat"], shuffled["shuffle_targets_seed"]) == (
        "main-dense",
        "msg32",
        2313,
    )
    assert why.expected("score-only") == {"group": "score-only", "feat": None}


def test_check_model(why, tmp_path):
    base, name = tmp_path, "S1+score-unseen-M-s0"
    run = f"{why.ROOT}/runs/{name}"
    helper.write_model(base / run, "S1+score", 0, feat=None, pack_subset="unseen")
    jobs, mock = why.rr_jobs, why.mock
    files = [jobs.CALIBRATION, *(jobs.SHARED / f for f in why.tables_cli.SHARED_FILES)]
    files += [mock.PACK / f for f in why.SCORE]
    for f in files:
        f = base / f.relative_to(why.RUNS)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f.name, encoding="utf-8")
    pack = base / mock.PACK.relative_to(why.RUNS)
    known = base / why.tables_cli.PACKS.relative_to(why.RUNS) / "all/manifest.json"
    known.parent.mkdir(parents=True)
    source = {f: why.retest.sha(pack / f) for f in ("windows.npz", "manifest.json")}
    known.write_text(json.dumps({"source_pack_sha256": source}), encoding="utf-8")
    assert why.check_model(base, run, "S1+score-unseen", 0)[2] == ["沒有訓練前記下的檔"]
    record = base / why.ROOT / "inputs" / f"{name}.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(why.describe_inputs(name, base)), encoding="utf-8")
    step, hashes, bad = why.check_model(base, run, "S1+score-unseen", 0)
    assert (step, bad) == (20, []) and set(hashes) == {
        "config_sha256",
        "metrics_sha256",
        "checkpoint_sha256",
    }
    # 同一個資料夾當成對照來查：設定對不上
    assert "pack_subset" in why.check_model(base, run, "S1+score-matched", 0)[2][0]
    assert any("seed" in x for x in why.check_model(base, run, "S1+score-unseen", 1)[2])
    (pack / "fm_scores.npz").write_text("changed", encoding="utf-8")
    assert "不一樣" in why.check_model(base, run, "S1+score-unseen", 0)[2][0]
    old = "student-rerun-20261219/seen/s-score-only-s0"
    helper.write_model(base / old, "score-only", 0, feat=None, gpu="NVIDIA GeForce RTX 2080 Ti")
    assert why.check_model(base, old, "score-only", 0)[2] == []  # 舊的只列，不查顯示卡和輸入檔
    with pytest.raises(SystemExit):
        why.plan_models(base)  # 其他的都還沒練
    assert list(why.plan_models(base, smoke=True)) == [old]


def models(seeds, fpr, tpr=0.9, auroc=0.99, alarms=1):
    return {
        s: {
            "fpr_own": fpr,
            "tpr10_own": tpr,
            "tpr10_at_fpr1": tpr,
            "auroc10": auroc + 0.0001 * s,
            "alarms": dict.fromkeys(helper.CLEAN, alarms),
        }
        for s in seeds
    }


def test_pool_and_subset_and_shuffle_verdicts(why):
    assert why.pool_verdict(models(why.THREE, 0.05))["verdict"] == why.AGAINST
    assert why.pool_verdict(models(why.THREE, 0.15))["verdict"] == why.SUPPORT
    assert why.pool_verdict(models(why.THREE, 0.10))["verdict"] == why.UNCLEAR
    high = models(why.THREE, 0.40)
    assert why.subset_verdict(models(why.THREE, 0.20), high)["verdict"] == why.SUPPORT
    assert why.subset_verdict(models(why.THREE, 0.21), high)["verdict"] == why.UNCLEAR
    assert why.subset_verdict(models(why.THREE, 0.40), high)["verdict"] == why.AGAINST
    mixed = models(why.THREE, 0.10) | models((2,), 0.41)  # 有一次反而變多
    assert why.subset_verdict(mixed, high)["verdict"] == why.UNCLEAR
    real = models(why.THREE, 0.02, tpr=0.98, auroc=0.995)
    lost = models(why.THREE, 0.01, tpr=0.40, auroc=0.90)
    assert why.shuffle_verdict(real, lost)["verdict"] == why.SUPPORT
    nearly = models(why.THREE, 0.01, tpr=0.80, auroc=0.90)  # 偵測率只掉 18 個百分點
    assert why.shuffle_verdict(real, nearly)["verdict"] == why.AGAINST
    with pytest.raises(SystemExit):
        why.subset_verdict(models((0, 1), 0.2), high)


def test_false_alarm_limits_scale_with_the_number_of_trainings(why):
    five = why.false_alarms(models(why.FIRST, 0.0, alarms=10))
    assert (five["total"], five["limit"], five["ok"]) == (200, 188, False)
    assert five["file_limits"] == why.mock.FILE_LIMITS
    ten = why.false_alarms(models(range(10), 0.0, alarms=9))
    assert (ten["total"], ten["limit"], ten["ok"]) == (360, 377, True)
    assert ten["file_limits"]["correlated_signal_attack_1_masquerade"] == 106
    one_file = models(why.FIRST, 0.0, alarms=0)
    one_file[0]["alarms"]["correlated_signal_attack_1_masquerade"] = 54
    assert not why.false_alarms(one_file)["ok"]  # 合計沒超過，但有一檔超過


def test_seeds_and_fill_verdicts(why):
    old_a, old_b = models(why.FIRST, 0.031, alarms=12), models(why.FIRST, 0.016, alarms=6)
    again = why.seeds_verdict(
        models(why.SECOND, 0.03, alarms=12), models(why.SECOND, 0.016, alarms=6), old_a, old_b
    )
    assert again["verdict"] == why.SUPPORT and not again["ten"]["S1+dense"]["ok"]
    assert again["ten"]["main-dense"]["ok"]
    assert again["fpr_pp_score_only_minus_with_feat"]["mean"] == pytest.approx(1.45)
    fine = why.seeds_verdict(
        models(why.SECOND, 0.02, alarms=5), models(why.SECOND, 0.016, alarms=6), old_a, old_b
    )
    assert fine["verdict"] == why.UNCLEAR
    with pytest.raises(SystemExit):
        why.seeds_verdict(old_a, old_b, old_a, old_b)
    with_fill = models(why.FIRST, 0.016, alarms=6)
    same = why.fill_verdict(with_fill, models(why.FIRST, 0.016, alarms=6))
    assert same["verdict"] == why.AGAINST
    noisy = why.fill_verdict(with_fill, models(why.FIRST, 0.05, alarms=12))
    assert noisy["verdict"] == why.SUPPORT and not noisy["false_alarms"]["ok"]
    worse = {s: m | {"auroc10": m["auroc10"] - 0.02 - 0.001 * s} for s, m in with_fill.items()}
    assert why.fill_verdict(with_fill, worse)["verdict"] == why.SUPPORT


SHAPES = {  # 名稱：(攻擊窗的平均, 攻擊開始前的平均)
    "S1+pool": (8, 2.4),
    "S1+score-unseen": (8, 0),
    "S1+score-matched": (8, 2.4),
    "main-dense-shuffled": (2, 0),
    "S1+dense": (8, 0),
    "main-dense": (8, 0),
    "main-dense-nofill": (8, 0),
    "score-only": (8, 2.4),
}


def test_report_end_to_end(why, tmp_path, capsys):
    base, folder = tmp_path / "base", tmp_path / "why"
    helper.write_scores(why.mock, base)
    (folder / "scores").mkdir(parents=True)
    clean = {f"clean|{n}|index": i for n, i in helper.INDEX.items()}
    np.savez(folder / "windows.npz", dev_label=helper.LABEL, **clean)
    rng, saved = np.random.default_rng(5), {}
    for (group, _), run in why.all_runs().items():
        path = folder / why.retest.score_file(run)
        np.savez(path, **helper.fake(rng, *SHAPES[group]))
        saved[run] = why.retest.sha(path)
    (folder / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
    plan = {"smoke": False, "runs": dict.fromkeys(saved, {})}
    (folder / "result.json").write_text(json.dumps(plan), encoding="utf-8")
    args = ["report", "--scores", str(folder), "--base", str(base), "--out"]
    out = tmp_path / "out"
    why.main([*args, str(out)])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    found = {k: v["verdict"] for k, v in result["verdicts"].items()}
    assert found == {
        "甲": why.SUPPORT,
        "乙": why.SUPPORT,
        "丙": why.SUPPORT,
        "丁": why.UNCLEAR,
        "戊": why.AGAINST,
    }
    assert {g: len(m) for g, m in result["models"].items()} == {
        "S1+pool": 3,
        "S1+score-unseen": 3,
        "S1+score-matched": 3,
        "main-dense-shuffled": 3,
        "S1+dense": 5,
        "main-dense": 5,
        "main-dense-nofill": 5,
        "score-only": 3,
    }
    text = (out / "README.md").read_text(encoding="utf-8")
    assert text == capsys.readouterr().out[:-1] and "沒有碰考卷" in text
    assert text.count("**支持**") == 3 and "合計／上限" in text
    with pytest.raises(SystemExit):  # 不覆蓋
        why.main([*args, str(out)])
    with pytest.raises(SystemExit):  # 兩個資料夾放反
        why.main(["report", "--scores", str(base), "--base", str(folder), "--out", str(out) + "2"])
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(SystemExit):  # 分數檔被改過
        why.main([*args, str(tmp_path / "again")])
