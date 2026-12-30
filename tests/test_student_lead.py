"""2.3-21 補做的四組實驗：清單、訓練紀錄的檢查、四個判定，還有從頭到尾跑一次。"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import test_student_mock_exam as helper

from canfl.student import fm_train

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# 名稱的組: (訓練程式的組別, 種子, 額外的參數)，照工作單的表
REGISTERED = {
    "S1+pool": ("S1+pool", (3, 4, 5, 6, 7, 8, 9), None),
    "S1+dense-unseen": ("S1+dense", (0, 1, 2), "unseen"),
    "S1+dense-matched": ("S1+dense", (0, 1, 2), "matched"),
    "S1+dense-attack5": ("S1+dense", (0, 1, 2, 3, 4), "attack5"),
    "S1+dense-attack1": ("S1+dense", (0, 1, 2, 3, 4), "attack1"),
    "S1+dense-nofill": ("S1+dense-nofill", (0, 1, 2, 3, 4), None),
}


@pytest.fixture(scope="module")
def lead():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("student_lead")
    finally:
        sys.path.remove(str(SCRIPTS))


# ---- 清單 ----


def test_names_and_files(lead):
    want = {f"{g}-M-s{s}": (g, s) for g, (_, seeds, _) in REGISTERED.items() for s in seeds}
    assert lead.names() == want and len(want) == 28
    runs = lead.all_runs()
    assert len(set(runs.values())) == 28
    assert runs["S1+pool", 3] == "student-lead-20261231/runs/S1+pool-M-s3"
    base = {"manifest.json", "windows.npz"}
    assert {g: set(row[4]) - base for g, row in lead.TRAIN.items()} == {
        "S1+pool": {"fm_scores.npz"},
        "S1+dense-unseen": {"fm_msg_nll.npz", "fm_scores.npz"},
        "S1+dense-matched": {"fm_msg_nll.npz", "fm_scores.npz"},
        "S1+dense-attack5": {"fm_msg_nll.npz", "labels.npz"},
        "S1+dense-attack1": {"fm_msg_nll.npz", "labels.npz"},
        "S1+dense-nofill": {"fm_msg_nll.npz"},
    }
    assert all(base <= set(row[4]) and row[1] in fm_train.GROUPS for row in lead.TRAIN.values())


def option(command, flag):
    words = command.split()
    return words[words.index(flag) + 1] if flag in words else None


def check_line(lead, line, root):
    name, command = line.split("\t")
    group, seed = lead.names()[name]
    trained_as, _, subset = REGISTERED[group]
    record, training = command.split(" && PYTHONPATH")[1:]  # 先記檔，再訓練
    assert "scripts/student_lead.py inputs" in record and option(record, "--name") == name
    assert Path(option(record, "--to")) == root / "inputs"
    assert "-m canfl.student.fm_train" in training
    want = {
        "--group": trained_as,
        "--size": "M",
        "--seed": str(seed),
        "--schedule": "T",
        "--pack-subset": subset,
        "--select-scale": "percentile",
        "--feat": None,
        "--shuffle-targets": None,
        "--held-family": None,
    }
    assert {k: option(training, k) for k in want} == want
    assert Path(option(training, "--out")) == root / "runs" / name
    assert Path(option(training, "--pack")) == lead.mock.PACK
    return name


def test_jobs(lead, capsys):
    lead.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    root = lead.RUNS / "student-lead-20261231"
    assert [check_line(lead, x, root) for x in lines] == list(lead.names())
    assert not any("--smoke" in x for x in lines)
    lead.main(["jobs", "--smoke"])
    lines = capsys.readouterr().out.splitlines()
    assert lead.TRIAL.as_posix().endswith("demo-runs/student-lead-smoke-20261231")
    assert [check_line(lead, x, lead.TRIAL) for x in lines] == [
        "S1+pool-M-s3",
        "S1+dense-unseen-M-s0",
        "S1+dense-matched-M-s0",
        "S1+dense-attack5-M-s0",
        "S1+dense-attack1-M-s0",
        "S1+dense-nofill-M-s0",
    ]
    assert all(x.endswith("--select-scale percentile --smoke") for x in lines)


# ---- 檢查模型 ----


def test_expected_settings_follow_the_training_program(lead):
    for group, (trained_as, _, subset) in REGISTERED.items():
        want = lead.expected(group)
        last, start, _ = fm_train.schedule(trained_as, "T")
        assert (want["group"], want["schedule"]) == (trained_as, "T")
        assert (want["steps"], want["score_from_step"]) == (last, start)
        assert want["dense"] == (trained_as in fm_train.DENSE + fm_train.POOLED)
        assert want["local_fill"] == (trained_as not in fm_train.NO_LOCAL)
        assert want.get("pack_subset") == subset
        assert want["feat"] is None and want["shuffle_targets_seed"] is None
        assert want["checkpoints"] == fm_train.schedule(trained_as, "T")[2]
        assert want["pack_fill"] == (trained_as in fm_train.PACK_FILL)
        assert want["calibration_seed"] == fm_train.CAL_SEED
    assert (len(lead.CHECKPOINTS), len(lead.CHECKPOINTS_NOFILL)) == (17, 50)
    source = Path(fm_train.__file__).read_text(encoding="utf-8")
    assert all(f'"{k}":' in source for k in (*lead.expected("S1+pool"), *SOURCES, lead.FAMILIES))
    found = {g: lead.expected(g) for g in REGISTERED}
    assert {g: x["pack_windows"] for g, x in found.items() if "pack_windows" in x} == {
        "S1+dense-unseen": 1910,
        "S1+dense-matched": 1910,
        "S1+dense-attack5": 7104,
        "S1+dense-attack1": 6817,
    }
    kept = {g: x["pack_attack_windows"] for g, x in found.items() if "pack_attack_windows" in x}
    assert kept == {"S1+dense-attack5": 355, "S1+dense-attack1": 68}
    assert found["S1+dense-nofill"]["score_from_step"] == 1
    assert found["S1+pool"]["score_from_step"] == 10_558


@pytest.fixture
def base(lead, tmp_path):
    """假的主機資料夾：訓練會讀的檔都在。"""
    jobs, pack = lead.rr_jobs, lead.mock.PACK
    files = [jobs.CALIBRATION, *(jobs.SHARED / f for f in lead.tables_cli.SHARED_FILES)]
    files += [pack / f for f in {f for row in lead.TRAIN.values() for f in row[4]}]
    for f in files:
        f = tmp_path / f.relative_to(lead.RUNS)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f.name, encoding="utf-8")
    pack = tmp_path / pack.relative_to(lead.RUNS)
    made = {"window_uid_sha256": "pack-uid", "fm_sha256": "teacher"}
    (pack / "manifest.json").write_text(json.dumps(made), encoding="utf-8")
    shared = tmp_path / jobs.SHARED.relative_to(lead.RUNS) / "manifest.json"
    shared.write_text(json.dumps({"local_uid_sha256": "local-uid"}), encoding="utf-8")
    known = tmp_path / lead.tables_cli.PACKS.relative_to(lead.RUNS) / "all/manifest.json"
    known.parent.mkdir(parents=True)
    source = {f: lead.retest.sha(pack / f) for f in ("windows.npz", "manifest.json")}
    known.write_text(json.dumps({"source_pack_sha256": source}), encoding="utf-8")
    return tmp_path


SOURCES = ("pack", "pack_uid_sha256", "pack_fm_sha256", "local_uid_sha256")
KEPT = {  # 假的：每一類各留了幾窗
    "S1+dense-attack5": {"accelerator": 80, "fuzzing": 5, "max_speedometer": 270},
    "S1+dense-attack1": {"accelerator": 18, "max_speedometer": 50},
}
TERMS = {"S1+pool": ("local_mlm", "fm_score"), "S1+dense-nofill": ("fm_score_msg",)}


def write_run(lead, base, group, seed, /, drop=(), record=True, metrics=None, **changes):
    """照正式排程寫一個假模型；``changes`` 改設定，``metrics`` 改成績檔。"""
    name = f"{group}-M-s{seed}"
    run = f"{lead.ROOT}/runs/{name}"
    steps = fm_train.schedule(REGISTERED[group][0], "T")[2]
    config = lead.expected(group) | {"seed": seed, "commit": "0123456789" * 4}
    config |= {"gpu": "NVIDIA GeForce RTX 4060 Ti", "exclude_dev_recordings": None}
    config |= {"pack": str(base / lead.mock.PACK.relative_to(lead.RUNS))}
    config |= {"pack_uid_sha256": "pack-uid", "pack_fm_sha256": "teacher"}
    config |= {"local_uid_sha256": "local-uid"}
    if group in KEPT:
        config["pack_attack_families"] = KEPT[group]
    config = {k: v for k, v in (config | changes).items() if k not in drop}
    dev = {str(s): {"macro_auc": 0.95 if s in steps[3:5] else 0.9} for s in steps}  # 同分選前面
    terms = TERMS.get(group, ("local_mlm", "fm_score_msg"))
    found = {"development": dev, "selected_step": steps[3]}
    found |= {"loss": [{"step": steps[-1], **dict.fromkeys(terms, 0.1)}]} | (metrics or {})
    (base / run).mkdir(parents=True)
    (base / run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (base / run / "metrics.json").write_text(json.dumps(found), encoding="utf-8")
    (base / run / f"step-{found['selected_step']}.pt").write_bytes(b"weights")
    if record:
        path = base / lead.ROOT / "inputs" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lead.describe_inputs(name, base)), encoding="utf-8")
    return run


@pytest.mark.parametrize("group", list(REGISTERED))
def test_a_correct_model_passes(lead, base, group):
    seed = REGISTERED[group][1][0]
    run = write_run(lead, base, group, seed)
    step, hashes, bad = lead.check_model(base, run, group, seed)
    assert (step, bad) == (1024 if group == "S1+dense-nofill" else 10_941, [])
    assert set(hashes) == {"config_sha256", "metrics_sha256", "checkpoint_sha256"}


@pytest.mark.parametrize(
    ("group", "changes", "word"),
    [
        ("S1+pool", {"group": "S1+dense"}, "group"),
        ("S1+pool", {"seed": 4}, "seed"),
        ("S1+pool", {"size": "S"}, "size"),
        ("S1+pool", {"schedule": "J"}, "schedule"),
        ("S1+pool", {"steps": 10_557}, "steps"),
        ("S1+pool", {"dense": False}, "dense"),
        ("S1+pool", {"feat": "msg32"}, "feat"),
        ("S1+pool", {"score_from_step": 1}, "score_from_step"),
        ("S1+pool", {"shuffle_targets_seed": 2313}, "shuffle_targets_seed"),
        ("S1+pool", {"select_scale": "q_align"}, "select_scale"),
        ("S1+pool", {"held_family": "fuzzing"}, "held_family"),
        ("S1+pool", {"smoke": True}, "smoke"),
        ("S1+pool", {"commit": "abc"}, "提交編號"),
        ("S1+pool", {"gpu": "NVIDIA GeForce RTX 2080 Ti"}, "顯示卡"),
        ("S1+pool", {"pack_windows": 8192}, "不該有"),
        ("S1+pool", {"pack_subset": None}, "不該有"),
        ("S1+dense-unseen", {"pack_subset": "matched"}, "pack_subset"),
        ("S1+dense-unseen", {"pack_windows": 1909}, "pack_windows"),
        ("S1+dense-matched", {"pack_attack_windows": 355}, "不該有"),
        ("S1+dense-attack5", {"pack_attack_windows": 354}, "pack_attack_windows"),
        ("S1+dense-attack1", {"pack_windows": 7104}, "pack_windows"),
        ("S1+dense-attack5", {"pack_attack_families": {"fuzzing": 354}}, "加起來是 354"),
        ("S1+dense-attack5", {"pack_attack_families": None}, "pack_attack_families"),
        ("S1+dense-attack5", {"pack_attack_families": {"a": 356, "b": -1}}, "每一類的窗數"),
        ("S1+dense-unseen", {"pack_attack_families": {"fuzzing": 355}}, "不該有"),
        ("S1+pool", {"pack": "K/fuzzing"}, "pack："),
        ("S1+pool", {"pack": None}, "pack："),
        ("S1+pool", {"pack_uid_sha256": "other"}, "pack_uid_sha256"),
        ("S1+pool", {"pack_fm_sha256": "other"}, "pack_fm_sha256"),
        ("S1+pool", {"local_uid_sha256": "other"}, "local_uid_sha256"),
        ("S1+pool", {"pack_fill": True}, "pack_fill"),
        ("S1+pool", {"calibration_seed": 2311}, "calibration_seed"),
        ("S1+pool", {"exclude_dev_recordings": ["fuzzing_attack_2"]}, "exclude_dev_recordings"),
        ("S1+pool", {"commit": "z" * 40}, "提交編號"),
        ("S1+pool", {"commit": "a" * 41}, "提交編號"),
        ("S1+dense-nofill", {"local_fill": True}, "local_fill"),
        ("S1+dense-nofill", {"score_from_step": 10_558}, "score_from_step"),
    ],
)
def test_wrong_settings_are_caught(lead, base, group, changes, word):
    seed = REGISTERED[group][1][0]
    run = write_run(lead, base, group, seed, **changes)
    bad = lead.check_model(base, run, group, seed)[2]
    assert len(bad) == 1 and word in bad[0]


FIELDS = ("steps", "feat", "shuffle_targets_seed", "pack_attack_windows", "pack_fill")


@pytest.mark.parametrize("field", [*FIELDS, "exclude_dev_recordings"])
def test_missing_fields_are_caught(lead, base, field):
    run = write_run(lead, base, "S1+dense-attack5", 0, drop=(field,))
    bad = lead.check_model(base, run, "S1+dense-attack5", 0)[2]
    assert len(bad) == 1 and field in bad[0] and "沒有記錄" in bad[0]


@pytest.mark.parametrize("field", [*SOURCES, "pack_attack_families", "commit", "checkpoints"])
def test_missing_sources_are_caught(lead, base, field):
    run = write_run(lead, base, "S1+dense-attack5", 0, drop=(field,))
    bad = lead.check_model(base, run, "S1+dense-attack5", 0)[2]
    assert bad and any(field in x or "提交編號" in x for x in bad)


def test_empty_list_of_excluded_recordings_is_fine(lead, base):
    run = write_run(lead, base, "S1+pool", 3, exclude_dev_recordings=[])
    assert lead.check_model(base, run, "S1+pool", 3)[2] == []


def test_checkpoints_must_follow_the_schedule(lead, base):
    """紀錄和成績互相一致，但不是登記的排程；還有成績少一個、一個都沒有。"""
    scored = {"20": {"macro_auc": 0.9}}
    only = {"development": scored, "selected_step": 20}
    run = write_run(lead, base, "S1+pool", 3, checkpoints=[20], metrics=only)
    bad = lead.check_model(base, run, "S1+pool", 3)[2]
    assert len(bad) == 1 and bad[0].startswith("checkpoints")
    run = write_run(lead, base, "S1+pool", 4, metrics=only)
    bad = lead.check_model(base, run, "S1+pool", 4)[2]
    assert [x.split("：")[0] for x in bad] == ["development", "selected_step"]
    dev = {str(s): {"macro_auc": 0.95 if s == 10_941 else 0.9} for s in lead.CHECKPOINTS[:-1]}
    run = write_run(lead, base, "S1+pool", 5, metrics={"development": dev})
    bad = lead.check_model(base, run, "S1+pool", 5)[2]
    assert len(bad) == 1 and bad[0].startswith("development")
    run = write_run(lead, base, "S1+pool", 6, metrics={"development": {}})
    assert lead.check_model(base, run, "S1+pool", 6)[2][0].startswith("development")


@pytest.mark.parametrize(
    ("group", "terms"),
    [
        ("S1+pool", ("local_mlm", "fm_score_msg")),
        ("S1+dense-unseen", ("local_mlm", "fm_score")),
        ("S1+dense-attack5", ("local_mlm", "fm_score_msg", "fm_feat")),
        ("S1+dense-attack1", ("local_mlm",)),
        ("S1+dense-nofill", ("local_mlm", "fm_score_msg")),
        ("S1+dense-nofill", None),
    ],
)
def test_loss_terms_must_be_those_of_the_group(lead, base, group, terms):
    seed = REGISTERED[group][1][0]
    loss = [{"step": 12_605, **dict.fromkeys(terms, 0.1)}] if terms else []
    run = write_run(lead, base, group, seed, metrics={"loss": loss})
    bad = lead.check_model(base, run, group, seed)[2]
    assert len(bad) == 1 and bad[0].startswith("loss")


def test_the_forged_record_of_the_review_is_refused(lead, base):
    """審查時做出來的假紀錄：每一項都要各自列出來。"""
    group, terms = "S1+dense-nofill", {"local_mlm": 0.1, "fm_score_msg": 0.1}
    metrics = {"development": {"20": {"macro_auc": 0.9}}, "selected_step": 20}
    metrics["loss"] = [{"step": 12_605, **terms}]
    changes = {"pack": "wrong", "pack_uid_sha256": "wrong", "pack_fm_sha256": "wrong"}
    changes |= {"pack_fill": True, "commit": "z" * 40}
    run = write_run(lead, base, group, 0, metrics=metrics, **changes)
    bad = lead.check_model(base, run, group, 0)[2]
    want = ("pack", "pack_uid_sha256", "pack_fm_sha256", "pack_fill", "提交編號不對")
    want += ("development", "selected_step", "loss")
    assert sorted(x.split("：")[0] for x in bad) == sorted(want)


def test_recorded_inputs_and_plan(lead, base):
    group = "S1+dense-attack5"
    run = write_run(lead, base, group, 0, record=False)
    assert lead.check_model(base, run, group, 0)[2] == ["沒有訓練前記下的檔"]
    with pytest.raises(SystemExit):
        lead.plan_models(base, smoke=True)
    record = base / lead.ROOT / "inputs" / f"{group}-M-s0.json"
    record.parent.mkdir(parents=True)
    found = lead.describe_inputs(f"{group}-M-s0", base)
    assert "pack/labels.npz" in found["files"] and "pack/fm_scores.npz" not in found["files"]
    record.write_text(json.dumps(found), encoding="utf-8")
    assert lead.check_model(base, run, group, 0)[2] == []
    plan = lead.plan_models(base, smoke=True)
    assert list(plan) == [run] and plan[run]["pack_attack_families"] == KEPT[group]
    with pytest.raises(SystemExit):
        lead.plan_models(base)  # 其他的都還沒練
    pack = base / lead.mock.PACK.relative_to(lead.RUNS)
    (pack / "labels.npz").write_text("changed", encoding="utf-8")
    assert "不一樣" in lead.check_model(base, run, group, 0)[2][0]
    (pack / "windows.npz").write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit):
        lead.describe_inputs(f"{group}-M-s0", base)


def test_nothing_to_score_and_unknown_names_stop(lead, tmp_path):
    with pytest.raises(SystemExit):
        lead.plan_models(tmp_path, smoke=True)
    with pytest.raises(SystemExit):
        lead.main(["inputs", "--name", "S1+pool-M-s0", "--to", str(tmp_path)])  # 2.3-20 練過的


# ---- 判定 ----


def models(seeds, fpr=0.03, tpr=0.9, auroc=0.99, alarms=1, wobble=0.0):
    """``wobble``：各次在平均上下輪流加減這麼多（次數是雙數時平均不變）。"""
    sign = {s: 1 if i % 2 else -1 for i, s in enumerate(seeds)}
    return {
        s: {
            "fpr_own": fpr + wobble * sign[s],
            "tpr10_own": tpr + wobble * sign[s],
            "tpr10_at_fpr1": tpr,
            "auroc10": auroc,
            "alarms": dict.fromkeys(helper.CLEAN, alarms),
        }
        for s in seeds
    }


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({"fpr": 0.08}, "支持"),  # 只有誤報差的區間在 0 以上
        ({"tpr": 0.85}, "支持"),  # 只有偵測差的區間在 0 以上
        ({"fpr": 0.02, "tpr": 0.85}, "支持"),  # 誤報比較少，但偵測明顯比較差
        ({}, "不支持"),  # 完全一樣：兩個平均都剛好是 0
        ({"fpr": 0.02, "tpr": 0.95}, "不支持"),
        ({"fpr": 0.04, "wobble": 0.03}, "分不出來"),  # 平均大於 0，區間包含 0
        ({"fpr": 0.02, "tpr": 0.89, "wobble": 0.03}, "分不出來"),  # 只有一個平均小於等於 0
    ],
)
def test_answers_verdict(lead, changes, verdict):
    found = lead.answers_verdict(models(lead.TEN, **changes), models(lead.TEN))
    assert found["verdict"] == verdict


def test_answers_numbers(lead):
    pool = models(lead.TEN, fpr=0.05, tpr=0.80, wobble=0.01, alarms=10)
    found = lead.answers_verdict(pool, models(lead.TEN))
    fpr, tpr = found["fpr_pp_pool_minus_dense"], found["tpr_pp_dense_minus_pool"]
    assert (fpr["mean"], tpr["mean"]) == (pytest.approx(2.0), pytest.approx(10.0))
    half = 2.262 * np.std(fpr["diffs"], ddof=1) / np.sqrt(10)
    assert (fpr["low"], fpr["high"]) == (pytest.approx(2 - half), pytest.approx(2 + half))
    alarms = found["false_alarms"]
    assert (alarms["total"], alarms["limit"], alarms["ok"]) == (400, 377, False)
    for seeds in (range(9), range(1, 11)):
        with pytest.raises(SystemExit):
            lead.answers_verdict(models(seeds), models(lead.TEN))
        with pytest.raises(SystemExit):
            lead.answers_verdict(models(lead.TEN), models(seeds))


@pytest.mark.parametrize(
    ("rate", "verdict"),
    [
        (0.0, "支持"),
        (0.05, "支持"),
        (0.0501, "分不出來"),
        (0.1499, "分不出來"),
        (0.15, "不支持"),
        (0.4, "不支持"),
    ],
)
def test_matched_verdict(lead, rate, verdict):
    found = lead.matched_verdict(models(lead.THREE, fpr=rate))
    assert found["verdict"] == verdict and found["fpr_own"] == pytest.approx(rate)
    with pytest.raises(SystemExit):
        lead.matched_verdict(models((0, 1), fpr=rate))


@pytest.mark.parametrize(
    ("tpr", "auroc", "verdict"),
    [
        (0.0, 0.0, "支持"),
        (-0.05, -0.01, "支持"),  # 反而變好
        (0.0499, 0.0099, "支持"),
        (0.05, 0.0, "分不出來"),  # 剛好 5 個百分點，不算「不到」
        (0.0, 0.01, "分不出來"),
        (0.1499, 0.0299, "分不出來"),
        (0.15, 0.0, "不支持"),  # 剛好 15 個百分點，算「以上」
        (0.0, 0.03, "不支持"),
        (0.3, 0.1, "不支持"),
    ],
)
def test_attack_verdict(lead, tpr, auroc, verdict):
    original = models(lead.FIRST, tpr=0.95, auroc=0.99)
    fewer = models(lead.FIRST, tpr=0.95 - tpr, auroc=0.99 - auroc, alarms=10)
    found = lead.attack_verdict(original, fewer)
    assert found["verdict"] == verdict
    diffs = found["original_minus_fewer"]
    assert set(diffs) == set(lead.why.KEYS)
    assert diffs["tpr10_own"]["mean"] == pytest.approx(tpr, abs=1e-12)
    assert (found["false_alarms"]["total"], found["false_alarms"]["limit"]) == (200, 188)
    with pytest.raises(SystemExit):
        lead.attack_verdict(original, models((0, 1, 2, 3, 5)))


def test_fill_verdict_is_the_rule_of_2_3_20(lead):
    with_fill = models(lead.FIRST, alarms=6)
    same = lead.fill_verdict(with_fill, models(lead.FIRST, alarms=6))
    assert same == lead.why.fill_verdict(with_fill, models(lead.FIRST, alarms=6))
    assert same["verdict"] == lead.AGAINST
    noisy = lead.fill_verdict(with_fill, models(lead.FIRST, alarms=12))
    assert noisy["verdict"] == lead.SUPPORT and not noisy["false_alarms"]["ok"]
    worse = lead.fill_verdict(with_fill, models(lead.FIRST, alarms=6, auroc=0.97))
    assert worse["verdict"] == lead.SUPPORT and worse["false_alarms"]["ok"]
    with pytest.raises(SystemExit):
        lead.fill_verdict(with_fill, models(lead.THREE))


def test_two_batches_of_seeds_must_make_ten(lead):
    ten = lead.join(models(range(3)), models(range(3, 10)), "S1+pool")
    assert list(ten) == list(range(10))
    for old, new in ((range(4), range(3, 10)), (range(3), range(3, 9)), (range(2), range(3, 11))):
        with pytest.raises(SystemExit):  # 重複、少一個、數量對但不是 0～9
            lead.join(models(old), models(new), "S1+pool")


# ---- 從頭到尾 ----

SHAPES = {  # 這次的組：(攻擊窗的平均, 攻擊開始前的平均)
    "S1+pool": (8, 2.4),
    "S1+dense-unseen": (8, 0),
    "S1+dense-matched": (8, 0),
    "S1+dense-attack5": (8, 0),
    "S1+dense-attack1": (2, 0),
    "S1+dense-nofill": (8, 2.4),
}
WHY_SHAPES = {  # 2.3-20 的組
    "S1+pool": (8, 2.4),
    "S1+score-unseen": (8, 0),
    "S1+score-matched": (8, 2.4),
}


def write_scores(module, folder, shapes, seed, label=helper.LABEL):
    (folder / "scores").mkdir(parents=True)
    clean = {f"clean|{n}|index": i for n, i in helper.INDEX.items()}
    np.savez(folder / "windows.npz", dev_label=label, **clean)
    rng, saved = np.random.default_rng(seed), {}
    for (group, _), run in module.all_runs().items():
        path = folder / module.retest.score_file(run)
        head = group != "S1+dense-nofill"  # 沒練填空的只有分數頭
        values = helper.fake(rng, *shapes.get(group, (8, 0)))
        np.savez(path, **{k: v for k, v in values.items() if head or k.endswith("|head")})
        saved[run] = module.retest.sha(path)
    (folder / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
    kept = {run: KEPT.get(group) for (group, _), run in module.all_runs().items()}
    runs = {run: {"pack_attack_families": kept[run]} if kept[run] else {} for run in saved}
    plan = {"smoke": False, "runs": runs}
    (folder / "result.json").write_text(json.dumps(plan), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def folders(lead, tmp_path_factory):
    root = tmp_path_factory.mktemp("scores")
    helper.write_scores(lead.mock, root / "base")
    write_scores(lead.why, root / "why", WHY_SHAPES, 5)
    write_scores(lead, root / "lead", SHAPES, 6)
    return root


def arguments(root, out, **changes):
    paths = {"scores": root / "lead", "why": root / "why", "base": root / "base", "out": out}
    return ["report", *(x for k, v in (paths | changes).items() for x in (f"--{k}", str(v)))]


def test_report_end_to_end(lead, folders, tmp_path, capsys):
    out = tmp_path / "out"
    lead.main(arguments(folders, out))
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert {k: v["verdict"] for k, v in result["verdicts"].items()} == {
        "實驗一": lead.SUPPORT,
        "實驗二": lead.SUPPORT,
        "實驗三，攻擊佔 5%": lead.SUPPORT,
        "實驗三，攻擊佔 1%": lead.AGAINST,
        "實驗四": lead.SUPPORT,
    }
    assert result["script_sha256"] == lead.retest.sha(SCRIPTS / "student_lead.py")
    counts = {g: len(m) for g, m in result["models"].items()}
    assert counts == {
        "S1+pool": 10,
        "S1+dense-unseen": 3,
        "S1+dense-matched": 3,
        "S1+dense-attack5": 5,
        "S1+dense-attack1": 5,
        "S1+dense-nofill": 5,
        "S1+dense（種子 0～4）": 5,
        "S1+dense（種子 5～9）": 5,
        "S1+dense（種子 0～9）": 10,
        "S1+score-unseen": 3,
        "S1+score-matched": 3,
    }
    # 數字真的來自該讀的那一份：2.3-19 的種子 0～4、2.3-20 的種子 5～9
    base = lead.mock.by_group(*lead.mock.load_scores(folders / "base"))["S1+dense"]
    before = lead.why.load_scores(folders / "why")[0]
    ten = result["models"]["S1+dense（種子 0～9）"]
    want = [base[s]["auroc10"] for s in range(5)]
    want += [before["S1+dense", s]["auroc10"] for s in range(5, 10)]
    assert [ten[str(s)]["auroc10"] for s in range(10)] == want
    text = (out / "README.md").read_text(encoding="utf-8")
    assert text == capsys.readouterr().out[:-1]
    assert text.count("**支持**") == 4 and text.count("**不支持**") == 1
    assert result["pack_attack_families"] == KEPT
    assert "| accelerator | 80 | 18 |" in text and "| fuzzing | 5 | 0 |" in text
    assert "| 合計 | 355 | 68 |" in text and "另外算" not in text
    assert "各留了幾窗" in text and "沒有拿來打分" in text and "／377" in text
    assert "`S1+score-matched`" in text and "nan" not in text
    with pytest.raises(SystemExit):  # 不覆蓋
        lead.main(arguments(folders, out))


@pytest.mark.parametrize(
    "swap", [{"scores": "why"}, {"why": "lead"}, {"base": "why"}, {"scores": "base"}]
)
def test_report_stops_on_the_wrong_folder(lead, folders, tmp_path, swap):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        lead.main(arguments(folders, out, **{k: folders / v for k, v in swap.items()}))
    assert not out.exists()


def test_report_stops_when_labels_or_scores_differ(lead, folders, tmp_path):
    label = np.roll(helper.LABEL, 1)
    write_scores(lead, tmp_path / "lead", SHAPES, 6, label)
    write_scores(lead.why, tmp_path / "why", WHY_SHAPES, 5, label)
    out = tmp_path / "out"
    for change in ({"scores": tmp_path / "lead"}, {"why": tmp_path / "why"}):
        with pytest.raises(SystemExit, match="窗不一樣，dev_label 的內容不同"):
            lead.main(arguments(folders, out, **change))
    path = write_scores(lead, tmp_path / "changed", SHAPES, 6)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="記下的不一樣"):
        lead.main(arguments(folders, out, scores=tmp_path / "changed"))
    assert not out.exists()


def test_same_windows_compares_every_array(lead, tmp_path):
    arrays = {"dev_label": np.arange(4), "dev_uid": np.arange(4), "cal": np.array(["a", "b"])}
    changes = {
        "same": {},
        "content": {"dev_uid": np.array([0, 1, 3, 2])},
        "text": {"cal": np.array(["a", "c"])},
        "shape": {"dev_uid": np.arange(4).reshape(2, 2)},
        "extra": {"more": np.arange(2)},
    }
    for name, change in ({"first": {}} | changes).items():
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "windows.npz", **(arrays | change))
    (tmp_path / "fewer").mkdir()
    np.savez(tmp_path / "fewer/windows.npz", dev_label=arrays["dev_label"], cal=arrays["cal"])
    first, same = tmp_path / "first", tmp_path / "same"
    lead.same_windows([first, same, same])
    words = {"content": "dev_uid 的內容", "text": "cal 的內容", "shape": "dev_uid 的形狀"}
    for name, word in (words | {"extra": "more", "fewer": "dev_uid"}).items():
        for folders in ([first, same, tmp_path / name], [first, tmp_path / name, same]):
            with pytest.raises(SystemExit, match=word):
                lead.same_windows(folders)


def test_attack_families_must_agree_between_seeds(lead):
    def runs():
        found = lead.all_runs().items()
        return {
            run: {"pack_attack_families": KEPT[g]} if g in KEPT else {} for (g, _), run in found
        }

    assert lead.attack_families(runs()) == KEPT
    one = lead.all_runs()["S1+dense-attack1", 3]
    for wrong in ({"accelerator": 19, "max_speedometer": 49}, None):
        with pytest.raises(SystemExit, match="不一樣"):
            lead.attack_families(runs() | {one: {"pack_attack_families": wrong}})
    with pytest.raises(SystemExit, match="加起來"):
        five = {lead.all_runs()["S1+dense-attack1", s] for s in range(5)}
        lead.attack_families(runs() | dict.fromkeys(five, {"pack_attack_families": {"a": 67}}))


def test_summary_stops_when_seeds_do_not_match(lead):
    new = {(g, s): models((s,))[s] for g, (_, seeds, _) in REGISTERED.items() for s in seeds}
    before = {("S1+pool", s): models((s,))[s] for s in range(3)}
    before |= {("S1+dense", s): models((s,))[s] for s in range(5, 10)}
    before |= {(f"S1+score-{k}", s): models((s,))[s] for k in ("unseen", "matched") for s in (0, 1)}
    base = {"S1+dense": models(range(5))}
    groups, verdicts = lead.summarize(new, before, base)
    assert len(verdicts) == 5 and len(groups["S1+pool"]) == 10
    for gone in new:
        if gone[0] != "S1+dense-unseen":  # 這一組只列，不判定
            with pytest.raises(SystemExit):
                lead.summarize({k: v for k, v in new.items() if k != gone}, before, base)
    for gone in (("S1+pool", 0), ("S1+dense", 7)):
        with pytest.raises(SystemExit):
            lead.summarize(new, {k: v for k, v in before.items() if k != gone}, base)
    with pytest.raises(SystemExit):
        lead.summarize(new, before, {"S1+dense": models(range(4))})
