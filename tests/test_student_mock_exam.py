"""2.3-19 模擬考版的四關：清單、上限、判定、挑選的順序，還有不碰考卷的窗。"""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from canfl.student import fm_train
from canfl.student import gates as G

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def mock():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("student_mock_exam")
    finally:
        sys.path.remove(str(SCRIPTS))


def test_limits_follow_the_rule_of_2_2_28(mock):
    """每檔＝老師模型的誤報（取一位小數）加 5 個百分點；合計跟 2.2-28 一樣是 2.5%。"""
    assert sum(mock.CLEAN.values()) == mock.CLEAN_TOTAL
    for name, n in mock.CLEAN.items():
        rate = round(100 * mock.TEACHER_ALARMS[name] / n, 1) + 5
        assert mock.FILE_LIMITS[name] == int(round(rate, 1) * 10 * n * 5 // 1000)
    assert mock.total_limit(G.CLEAN_TOTAL) == G.GATE3_TOTAL  # 同一條規則，用在考卷就是 165
    assert mock.total_limit(mock.CLEAN_TOTAL) == 188
    assert [mock.total_limit(mock.CLEAN_TOTAL - n) for n in mock.CLEAN.values()] == [
        169,
        92,
        160,
        143,
    ]
    assert mock.rank_at_1_percent(G.CLEAN_TOTAL) == G.FPR1_RANK
    assert mock.rank_at_1_percent(mock.CLEAN_TOTAL) == 16


def test_models_and_jobs(mock, capsys):
    runs = mock.all_runs()
    assert len(runs) == len(set(runs.values())) == 33
    control = "student-dense-20261229/runs/S1+dense-shuffled-M-s2"
    assert runs["S1+dense-shuffled", 2, None] == control
    assert ("S1+dense-shuffled", 3, None) not in runs
    assert runs["S1+score", 2, None].endswith("C1b/S1+score-M-s2")
    assert runs["C", 3, None] == "student-retest-20261228/runs/C-M-s3"
    assert runs["main-dense", 1, None] == "student-rerun-20261219/seen/s-dense-s1"
    assert runs["main-dense", 4, None] == "student-dense-20261229/runs/main-dense-M-s4"
    old = mock.all_runs(unseen=True)
    assert len(old) == len(set(old.values())) == 96 and not set(old.values()) & set(runs.values())
    assert old["C", 2, "fuzzing"] == "student-fm-guided-20261129/C2-loo/fuzzing-C-M-s2"
    want = "student-rerun-20261219/loo/s-accelerator-dense-s0"
    assert old["main-dense", 0, "accelerator"] == want
    mock.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 10 and len({x.split("\t")[0] for x in lines}) == 10
    for line in lines:
        name, command = line.split("\t")
        group, seed = mock.new_names()[name]
        trained = mock.TRAINED_AS.get(group, group)
        assert f"--group {trained} --size M --seed {seed} --schedule T" in command
        assert ("--shuffle-targets 2313" in command) == (group == mock.SHUFFLED)
        assert f"inputs --name {name}" in command.split(" && ")[1]
        assert command.endswith("--select-scale percentile")
        assert ("--feat msg32" in command) == (group == "main-dense")
        assert command.count("K/all") == 1 and "held-family" not in command
    mock.main(["jobs", "--smoke"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all(x.endswith("--smoke") and "demo-runs" in x for x in lines)


def test_groups_exist_in_the_training_program(mock):
    assert {mock.TRAINED_AS.get(g, g) for g in mock.NAMES} <= set(fm_train.GROUPS)
    assert not set(mock.CANDIDATES) & {mock.SHUFFLED}
    assert fm_train.GROUPS["S1+dense"] == (True, False, False, False)
    assert "S1+dense" in fm_train.DENSE and "S1+dense" not in fm_train.NO_LOCAL


# ---- 假資料 ----

LABEL = np.repeat([0, *G.CLASSES10], [1000, *[76] * 10])


def fake(rng, attack, before, dev_normal=0.0, head=True):
    """校準窗是標準常態；``attack`` 是攻擊窗的平均，``before`` 是攻擊開始前的平均。"""
    parts = {"cal_a": rng.normal(size=4167), "cal_b": rng.normal(size=4167)}
    parts["dev"] = np.where(LABEL > 0, attack, dev_normal) + rng.normal(size=len(LABEL))
    out = {f"{k}|fill": v for k, v in parts.items()}
    for n, count in CLEAN.items():
        x = rng.normal(size=count + 50)
        x[:count] += before
        out[f"rec|{n}|fill"] = x
    if head:
        out |= {k.replace("fill", "head"): v + 0.0 for k, v in out.items()}
    return out


CLEAN = {
    "correlated_signal_attack_1_masquerade": 153,
    "max_speedometer_attack_1_masquerade": 766,
    "reverse_light_off_attack_2_masquerade": 227,
    "reverse_light_on_attack_2_masquerade": 362,
}
INDEX = {n: np.arange(c) for n, c in CLEAN.items()}
# 組別：(攻擊窗的平均, 攻擊開始前的平均)
SHAPES = {
    "S1+dense-shuffled": (2, 0),
    "S1+score": (8, 2.4),
    "main": (8, 2.2),
    "S1+dense": (8, 0),
    "main-dense": (8, 0),
    "C": (8, 1),
    "S1": (2, 0),
}


def make(mock, shapes=SHAPES):
    """{教法: {檔的組合: 五項}}。"""
    assert mock.CLEAN == CLEAN
    rng = np.random.default_rng(0)
    scores = {
        (g, s, None): mock.fused_scores(fake(rng, a, b, head=g != "S1"), INDEX)
        for g, (a, b) in shapes.items()
        for s in mock.SEEDS
    }
    out = {g: {} for g in mock.CANDIDATES}
    for label, files in mock.FILE_SETS.items():
        m = mock.by_group(scores, LABEL, files)
        for g in out:
            out[g][label] = mock.five_items(m[g], m["C"], m["S1"], files)
    return out


def verdicts(five):
    return {k: v["verdict"] for k, v in five.items()}


def test_metrics_by_hand(mock):
    z = fake(np.random.default_rng(1), 8, 0)
    m = mock.metrics(mock.fused_scores(z, INDEX), LABEL)
    lo, hi = np.quantile(z["cal_a|fill"], [0.5, 0.99])
    own = np.quantile((z["cal_b|fill"] - lo) / (hi - lo), 0.99)
    normal = np.concatenate([(z[f"rec|{n}|fill"][:c] - lo) / (hi - lo) for n, c in CLEAN.items()])
    assert m["threshold_own"] == pytest.approx(own)
    assert m["fpr_own"] == pytest.approx((normal > own).mean())
    assert sum(m["alarms"].values()) == (normal > own).sum()
    assert m["tpr10_own"] > 0.99 and m["auroc10"] > 0.99
    last = list(CLEAN)[-1]
    one = mock.metrics(mock.fused_scores(z, INDEX), LABEL, (last,))
    only = (z[f"rec|{last}|fill"][: CLEAN[last]] - lo) / (hi - lo)
    assert one["alarms"] == {last: (only > own).sum()}
    at1 = np.sort(only)[-4]  # 362 窗的 1% 是 3 窗，所以門檻是第 4 高
    attack = (z["dev|fill"][LABEL == 1] - lo) / (hi - lo)
    assert one["per_class"]["correlated_signal"]["tpr_at_fpr1"] == (attack > at1).mean()


def test_window_scores_fail_and_message_scores_pass(mock):
    items = make(mock)
    assert list(items["S1+dense"]) == list(mock.FILE_SETS) and len(mock.FILE_SETS) == 5
    assert verdicts(items["S1+score"]["全部"])["gate3a"] == G.FAIL
    assert verdicts(items["S1+score"]["全部"])["gate4"] == G.FAIL
    assert all(set(verdicts(v).values()) == {G.PASS} for v in items["S1+dense"].values())
    assert mock.choose(items) == "S1+dense"
    last = items["S1+dense"][list(mock.FILE_SETS)[-1]]
    last["gate4"]["verdict"] = G.FAIL  # 拿掉一個檔就不過，也不能選
    assert mock.choose(items) == "main-dense"
    items["main-dense"]["全部"]["gate1"]["verdict"] = G.UNCLEAR  # 分不出來不算過
    assert mock.choose(items) is None


@pytest.mark.parametrize("name", list(CLEAN))
def test_one_file_over_its_limit_is_enough_to_fail(mock, name):
    """有兩檔自己的上限比合計的 188 窗還大，那兩檔就是合計在管。"""
    limit = min(mock.FILE_LIMITS[name], 188)
    base = {s: {"alarms": dict.fromkeys(CLEAN, 0)} for s in mock.SEEDS}
    base[0]["alarms"][name] = limit
    assert mock.gate3a(base)["verdict"] == G.PASS
    base[1]["alarms"][name] = 1
    assert mock.gate3a(base)["verdict"] == G.FAIL


def test_total_limit(mock):
    base = {s: {"alarms": dict.fromkeys(CLEAN, 0)} for s in mock.SEEDS}
    base[0]["alarms"] = dict(zip(CLEAN, (50, 60, 60, 18), strict=True))
    found = mock.gate3a(base)
    assert (found["verdict"], found["total"], found["limit"]) == (G.PASS, 188, 188)
    base[4]["alarms"]["reverse_light_on_attack_2_masquerade"] = 1
    assert mock.gate3a(base)["verdict"] == G.FAIL
    # 拿掉窗最多的檔以後，合計上限也跟著變小
    files = mock.FILE_SETS["拿掉 max_speedometer_attack_1_masquerade"]
    found = mock.gate3a(base, files)
    assert (found["verdict"], found["total"], found["limit"]) == (G.FAIL, 129, 92)


def test_exam_windows_never_reach_the_scoring(mock):
    sets = {k: k for k in ("cal_a", "cal_b", "dev", "test")}
    sets |= {f"rec|{n}": n for n in CLEAN}
    sets["rec|max_speedometer_attack_2_masquerade"] = "exam"
    windows = {"dev_label": 1, "test_label": 2, "test_uid": 3, "cal_a_recording": 4}
    found = {n: (np.arange(c), c + 9) for n, c in CLEAN.items()}
    kept, left = mock.keep_only_mock(windows, sets, found)
    assert set(left) == {"cal_a", "cal_b", "dev", *(f"rec|{n}" for n in CLEAN)}
    assert not any(k.startswith("test") for k in kept)
    del sets["dev"]
    with pytest.raises(SystemExit):
        mock.keep_only_mock(windows, sets, found)


# ---- 檢查模型 ----


def write_model(path, group, seed, /, **changes):
    path.mkdir(parents=True)
    config = {"group": group, "size": "M", "seed": seed, "held_family": None, "smoke": False}
    config |= {
        "commit": "a" * 40,
        "gpu": "NVIDIA GeForce RTX 4060 Ti",
        "select_scale": "percentile",
    }
    dev = {"10": {"macro_auc": 0.9}, "20": {"macro_auc": 0.95}, "30": {"macro_auc": 0.95}}
    text = json.dumps(config | changes)
    (path / "config.json").write_text(text, encoding="utf-8")
    metrics = json.dumps({"development": dev, "selected_step": 20})
    (path / "metrics.json").write_text(metrics, encoding="utf-8")
    (path / "step-20.pt").write_bytes(b"weights")


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({}, None),
        ({"group": "main"}, "group"),
        ({"seed": 1}, "seed"),
        ({"smoke": True}, "smoke"),
        ({"held_family": "fuzzing"}, "held_family"),
        ({"gpu": "NVIDIA GeForce RTX 2080 Ti"}, "顯示卡"),
        ({"select_scale": "q_align"}, "q_align"),
        ({"shuffle_targets_seed": 2313}, "打亂"),
        ({"steps": 20}, None),
        ({"commit": "abc"}, "提交編號"),
    ],
)
def test_check_model(mock, tmp_path, changes, word):
    write_model(tmp_path / "C1b/S1-M-s0", "S1", 0, **changes)
    step, hashes, bad = mock.check_model(tmp_path, "C1b/S1-M-s0", "S1", 0, {})
    assert step == 20 and hashes["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert (bad == []) if word is None else (len(bad) == 1 and word in bad[0])
    held = mock.check_model(tmp_path, "C1b/S1-M-s0", "S1", 0, {}, family="fuzzing")[2]
    assert any("held_family" in x for x in held) == (word != "held_family")
    locked = {"C1b/S1-M-s0": hashes | {"checkpoint_sha256": "0"}}
    more = mock.check_model(tmp_path, "C1b/S1-M-s0", "S1", 0, locked)[2]
    assert len(more) == len(bad) + 1 and "checkpoint_sha256" in more[-1]
    if changes.get("steps") == 20:  # 最後一步剛好就是挑到的那一步：存檔也要跟鎖定檔一樣
        final = mock.check_model(tmp_path, "C1b/S1-M-s0", "S1", 0, locked, last=True)
        assert final[0] == 20 and "checkpoint_sha256" in final[2][-1]


def test_new_models_need_their_recorded_inputs(mock, tmp_path):
    base, name = tmp_path, "S1+dense-M-s0"
    run = f"{mock.NEW_ROOT}/runs/{name}"
    write_model(base / run, "S1+dense", 0)
    jobs = mock.rr_jobs
    files = [jobs.CALIBRATION, *(jobs.SHARED / f for f in mock.tables_cli.SHARED_FILES)]
    files += [mock.PACK / f for f in mock.PACK_FILES["S1+dense"]]
    for f in files:
        f = base / f.relative_to(mock.RUNS)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f.name, encoding="utf-8")
    pack = base / mock.PACK.relative_to(mock.RUNS)
    known = base / mock.tables_cli.PACKS.relative_to(mock.RUNS) / "all/manifest.json"
    known.parent.mkdir(parents=True)
    source = {f: mock.retest.sha(pack / f) for f in ("windows.npz", "manifest.json")}
    known.write_text(json.dumps({"source_pack_sha256": source}), encoding="utf-8")
    assert mock.check_model(base, run, "S1+dense", 0, {})[2] == ["沒有訓練前記下的檔"]
    record = base / mock.NEW_ROOT / "inputs" / f"{name}.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(mock.describe_inputs(name, base)), encoding="utf-8")
    assert mock.check_model(base, run, "S1+dense", 0, {})[2] == []
    (pack / "fm_msg_nll.npz").write_text("changed", encoding="utf-8")
    assert "不一樣" in mock.check_model(base, run, "S1+dense", 0, {})[2][0]
    (pack / "windows.npz").write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit):
        mock.describe_inputs(name, base)


def test_last_checkpoint_and_shuffled_control(mock, tmp_path):
    run = "C1b/S1-M-s1"
    write_model(tmp_path / run, "S1", 1, steps=30)
    assert mock.check_model(tmp_path, run, "S1", 1, {}, last=True)[2] == ["最後一步的存檔不見了"]
    (tmp_path / run / "step-30.pt").write_bytes(b"final")
    step, hashes, bad = mock.check_model(tmp_path, run, "S1", 1, {}, last=True)
    assert (step, bad) == (30, []) and hashes["checkpoint_sha256"] == hashlib.sha256(
        b"final"
    ).hexdigest()
    locked = {run: mock.check_model(tmp_path, run, "S1", 1, {})[1]}  # 鎖定的是挑到的那一步
    assert mock.check_model(tmp_path, run, "S1", 1, locked, last=True)[2] == []
    run = "x/S1+dense-shuffled-M-s0"
    write_model(tmp_path / run, "S1+dense", 0, shuffle_targets_seed=2313)
    assert mock.check_model(tmp_path, run, "S1+dense-shuffled", 0, {})[2] == []
    assert "打亂" in mock.check_model(tmp_path, run, "S1+dense", 0, {})[2][0]


def test_old_card_is_allowed_only_for_the_listed_models(mock, tmp_path):
    run, card = "loo/s-fuzzing-dense-s0", "NVIDIA GeForce RTX 2080 Ti"
    write_model(tmp_path / run, "main-dense", 0, held_family="fuzzing", gpu=card)
    assert mock.check_model(tmp_path, run, "main-dense", 0, {}, family="fuzzing")[2] == []
    assert "顯示卡" in mock.check_model(tmp_path, run, "main-dense", 0, {})[2][-1]


# ---- 從頭到尾 ----


def write_scores(mock, folder, unseen=False, last=False):
    (folder / "scores").mkdir(parents=True)
    clean = {f"clean|{n}|index": i for n, i in INDEX.items()}
    np.savez(folder / "windows.npz", dev_label=LABEL, **clean)
    rng, saved = np.random.default_rng(int(unseen)), {}
    for (group, *_), run in mock.all_runs(unseen).items():
        path = folder / mock.retest.score_file(run)
        np.savez(path, **fake(rng, *SHAPES[group], head=group != "S1"))
        saved[run] = mock.retest.sha(path)
    (folder / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
    plan = {"smoke": False, "unseen": unseen, "last": last, "runs": dict.fromkeys(saved, {})}
    (folder / "result.json").write_text(json.dumps(plan), encoding="utf-8")
    return path


def test_judge_end_to_end(mock, tmp_path, capsys):
    seen, unseen, final = tmp_path / "seen", tmp_path / "unseen", tmp_path / "final"
    path = write_scores(mock, seen)
    write_scores(mock, unseen, unseen=True)
    write_scores(mock, final, last=True)
    args = ["judge", "--scores", str(seen), "--unseen", str(unseen), "--last", str(final), "--out"]
    out = tmp_path / "judged"
    mock.main([*args, str(out)])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["chosen"] == "S1+dense"
    assert {g: len(v) for g, v in result["unseen"].items()} == {
        "S1+score": 5,
        "main": 5,
        "main-dense": 3,
        "C": 3,
        "S1": 5,
    }
    assert result["unseen"]["main-dense"][0]["tpr_at_fpr1"] > 0.99
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "換成「只教分數，每條訊息各一個」" in text and text == capsys.readouterr().out[:-1]
    assert text.count("只列、不拿來挑") == 2 and "分數打亂" in text
    assert len(result["models"]["S1+dense-shuffled"]) == 3
    assert set(result["last"]["items"]) == set(mock.CANDIDATES)
    with pytest.raises(SystemExit):  # 最後一步的分數不能當成挑出來的
        mock.main(["judge", "--scores", str(final), "--out", str(tmp_path / "mixed")])
    with pytest.raises(SystemExit):  # 不覆蓋
        mock.main([*args, str(out)])
    with pytest.raises(SystemExit):  # 兩個資料夾放反
        mock.main(["judge", "--scores", str(unseen), "--out", str(tmp_path / "swapped")])
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(SystemExit):  # 分數檔被改過
        mock.main([*args, str(tmp_path / "again")])
