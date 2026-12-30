"""2.3-23 定案前補的數據：清單、記檔、75 個模型的檢查、報表的每個數字。全部是假資料。"""

import importlib
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_student_lead as lead_helper
import test_student_mock_exam as helper

from canfl.student import data, fm_train
from canfl.student import gates as G

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
WEIGHTED = "S1+dense-attack1-weighted"
ONE = f"{WEIGHTED}-M-s0"
TABLES_ALL = "T-S1+dense-M-s0"
TABLES_HELD = "T-S1+dense-held-fuzzing-M-s1"
TEACHER_HELD = "S1+dense-held-max_speedometer-M-s2"
NORMAL = "S1+dense-normal"
NONE_LEFT = f"{NORMAL}-M-s0"
FINALS = (TABLES_ALL, TABLES_HELD, TEACHER_HELD)
KINDS = (ONE, NONE_LEFT, *FINALS)
ALL_NEW = [f"{g}-M-s{s}" for g in (WEIGHTED, NORMAL) for s in range(5)]
JUDGED = (
    "支持",
    "反而比較差",
    "看不出差別",
    "沒有確立",
    "沒過",
    "分不出來",
    "通過",
    "夠用",
    "過關",
)


@pytest.fixture(scope="module")
def supp():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("student_supplement")
    finally:
        sys.path.remove(str(SCRIPTS))


# ---- 清單 ----


def option(command, flag):
    words = command.split()
    assert words.count(flag) <= 1
    return words[words.index(flag) + 1] if flag in words else None


def check_line(supp, line, root):
    name, command = line.split("\t")
    record, training = command.split(" && PYTHONPATH")[1:]  # 先記檔，再訓練
    assert "scripts/student_supplement.py inputs" in record and option(record, "--name") == name
    assert Path(option(record, "--to")) == root / "inputs"
    assert "-m canfl.student.fm_train" in training
    weighted = name.startswith(WEIGHTED)
    want = {
        "--group": "S1+dense",
        "--size": "M",
        "--seed": name[-1],
        "--schedule": "T",
        "--pack-subset": "attack1" if weighted else "normal",
        "--score-weight": "teacher-top" if weighted else None,
        "--select-scale": "percentile",
        "--feat": None,
        "--shuffle-targets": None,
        "--held-family": None,
        "--exclude-dev-recordings": None,
    }
    assert {k: option(training, k) for k in want} == want
    assert Path(option(training, "--out")) == root / "runs" / name
    assert Path(option(training, "--pack")) == supp.mock.PACK
    return name


def test_jobs(supp, capsys):
    supp.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    root = supp.RUNS / "student-supp-20261231"
    assert [check_line(supp, x, root) for x in lines] == ALL_NEW
    assert len(lines) == 10
    assert not any("--smoke" in x for x in lines)
    supp.main(["jobs", "--smoke"])
    lines = capsys.readouterr().out.splitlines()
    assert supp.TRIAL.as_posix().endswith("demo-runs/student-supp-smoke-20261231")
    assert [check_line(supp, x, supp.TRIAL) for x in lines] == [ONE, NONE_LEFT]
    assert all(x.endswith("--smoke") for x in lines)


def test_the_command_differs_from_2_3_21_only_in_what_is_registered(supp):
    """拿掉加權（或換掉抽窗的方式）、名稱和資料夾，訓練指令跟沒加權的那一次一模一樣。"""

    def training(line):
        words = line.split(" && PYTHONPATH")[2].split()
        at = words.index("--out")
        return sorted(words[:at] + words[at + 2 :])

    new = training(supp.train_line(f"{WEIGHTED}-M-s3"))
    old = training(supp.lead.train_line("S1+dense-attack1-M-s3", "S1+dense-attack1", 3))
    assert new == sorted([*old, "--score-weight", "teacher-top"])
    new = training(supp.train_line(f"{NORMAL}-M-s3"))
    assert new == sorted(["normal" if x == "attack1" else x for x in old])


def test_seventy_five_models(supp):
    runs = supp.all_runs()
    assert len(runs) == len(set(runs.values())) == 75
    assert runs[NONE_LEFT] == f"student-supp-20261231/runs/{NONE_LEFT}"
    assert supp.identity(NONE_LEFT) == {
        "group": NORMAL,
        "score_source": "teacher",
        "held_family": None,
        "seed": 0,
    }
    assert runs[ONE] == f"student-supp-20261231/runs/{ONE}"
    assert runs[TABLES_HELD] == f"student-final-20261231/runs/{TABLES_HELD}"
    assert supp.identity(TABLES_HELD) == {
        "group": "S1+dense",
        "score_source": "tables",
        "held_family": "fuzzing",
        "seed": 1,
    }
    assert supp.identity(ONE)["group"] == WEIGHTED and supp.identity(ONE)["held_family"] is None


def test_registered_numbers_follow_the_training_program(supp):
    assert (supp.WEIGHT_SHARE, supp.WEIGHT_MASS) == (fm_train.WEIGHT_SHARE, fm_train.WEIGHT_MASS)
    assert (supp.FULL, supp.lead.SUBSETS[supp.PLAIN]["pack_subset"]) == fm_train.WEIGHTED
    assert supp.ATTACK_SHARE == fm_train.ATTACK_SHARES["attack1"]
    assert supp.ATTACK_SEED == fm_train.ATTACK_SEED
    last, start, steps = fm_train.schedule("S1+dense", "T")
    for name in KINDS:
        want = supp.expected(name)
        assert (want["steps"], want["score_from_step"]) == (last, start) == (12_605, 10_558)
        assert want["checkpoints"] == steps and len(steps) == 17
        assert want["group"] == "S1+dense" and want["dense"] is True
    assert supp.BEFORE_SCORES == start - 1 == steps[0]
    want = supp.expected(NONE_LEFT)
    assert want["pack_subset"] == fm_train.NORMAL_ONLY and want["pack_attack_windows"] == 0
    assert want["pack_windows"] == 8192 - 1443 == supp.WINDOWS - supp.ATTACKS == 6749
    source = Path(fm_train.__file__).read_text(encoding="utf-8")
    assert all(f'"{k}":' in source for k in (*supp.WEIGHT_FIELDS, *supp.expected(ONE)))
    # 抽窗、選最高的窗、權重，跟訓練程式的函式一樣
    rng = np.random.default_rng(3)
    attack = rng.permutation(np.arange(8192) < 1443)
    keep = supp.kept_windows(attack)
    np.testing.assert_array_equal(keep, fm_train.attack_subset(attack, 0.01))
    score, uids = rng.normal(size=6817).round(1).astype(np.float32), rng.permutation(6817)
    weights, top = fm_train.teacher_top_weights(score, uids)  # 四捨五入過，有很多同分
    np.testing.assert_array_equal(supp.top_windows(score, uids), top)
    assert len(top) == supp.TOP and len(keep) == supp.WINDOWS
    found = sorted({float(w) for w in weights}, reverse=True)
    assert found == pytest.approx(supp.WEIGHTS, abs=1e-5)


# ---- 假的主機資料夾 ----


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text, encoding="utf-8")


@pytest.fixture(scope="module")
def host(supp, tmp_path_factory):
    """訓練會讀的檔、以前記下的雜湊、同種子的舊模型。只讀；要改的測試用 ``base`` 的複本。"""
    root, sha = tmp_path_factory.mktemp("host"), supp.retest.sha

    def at(path):
        return root / path.relative_to(supp.RUNS)

    cli, final = supp.tables_cli, supp.final
    write(at(supp.rr_jobs.CALIBRATION), "calibration")
    shared = at(supp.rr_jobs.SHARED)
    for f in cli.SHARED_FILES:
        write(shared / f, {"local_uid_sha256": "local-uid"} if f == "manifest.json" else f)
    done = {"packs": {}, "calibration_sha256": sha(at(supp.rr_jobs.CALIBRATION))}
    done["shared_sha256"] = {f: sha(shared / f) for f in cli.SHARED_FILES}
    for name in cli.PACK_NAMES:
        held = None if name == "all" else name
        teacher, made = at(cli.SOURCE_PACKS) / name, at(final.PACKS) / name
        for f in ("windows.npz", "labels.npz", "fm_scores.npz", "fm_msg_nll.npz"):
            write(teacher / f, f"{name} {f}")
        uid = {"held_family": held, "window_uid_sha256": f"uid-{name}"}
        write(teacher / "manifest.json", uid | {"fm_sha256": "teacher"})
        source = {f: sha(teacher / f) for f in (*final.OLD_FILES, final.MSG)}
        write(at(cli.PACKS) / name / "manifest.json", {"source_pack_sha256": source})
        shutil.copytree(teacher, made)
        write(made / final.MSG, f"{name} two tables")
        record = uid | {"fm_sha256": "tables", "source_pack": str(teacher)}
        record |= {"scores_sha256": sha(made / final.MSG), "source_pack_sha256": source}
        write(made / "manifest.json", record)
        done["packs"][name] = {
            "held_family": held,
            "source_pack": str(teacher),
            "manifest_sha256": sha(made / "manifest.json"),
            "windows_sha256": source["windows.npz"],
            "scores_sha256": sha(made / final.MSG),
            "teacher_scores_sha256": source[final.MSG],
            "teacher_manifest_sha256": source["manifest.json"],
        }
    write(at(final.PACKS) / final.DONE, done)
    for s in range(5):
        name = f"S1+dense-attack1-M-s{s}"
        found = supp.lead.describe_inputs(name, root)
        write(root / supp.lead.ROOT / "inputs" / f"{name}.json", found)
        old = settings(supp, root, f"{WEIGHTED}-M-s{s}")
        old = {k: v for k, v in old.items() if k not in supp.WEIGHT_FIELDS} | {"commit": "b" * 40}
        write(root / supp.lead.ROOT / "runs" / name / "config.json", old)
        old = settings(supp, root, f"T-S1+dense-M-s{s}") | {"pack": "K/all", "commit": "b" * 40}
        write(root / supp.mock.run_path("S1+dense", s) / "config.json", old)
    for name in KINDS:
        write_run(supp, root, name)
    return root


@pytest.fixture
def base(supp, host, tmp_path):
    """可以改的複本。知識包的紀錄裡有路徑，所以把舊路徑換成新的。"""
    root = tmp_path / "host"
    shutil.copytree(host, root)
    old, new = json.dumps(str(host))[1:-1], json.dumps(str(root))[1:-1]
    for p in root.rglob("*.json"):
        text = p.read_text(encoding="utf-8")
        if old in text:
            p.write_text(text.replace(old, new), encoding="utf-8")
    # manifest 裡的路徑換了，complete.json 和訓練前記下的雜湊也要跟著換
    done_path = supp.final.pack_path("tables", None, root).parent / supp.final.DONE
    done = json.loads(done_path.read_text(encoding="utf-8"))
    for name, row in done["packs"].items():
        row["manifest_sha256"] = supp.retest.sha(done_path.parent / name / "manifest.json")
    write(done_path, done)
    for name in KINDS:
        write_record(supp, root, name)
    return root


KEPT = {"accelerator": 18, "max_speedometer": 50}


def settings(supp, root, name):
    """一個正確模型的 ``config.json``。"""
    config = supp.expected(name)
    seed, pack = config["seed"], supp.pack_of(root, name)
    made = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    config |= {"commit": "0123456789" * 4, "gpu": "NVIDIA GeForce RTX 4060 Ti"}
    config |= {"exclude_dev_recordings": None, "pack": str(pack), "local_uid_sha256": "local-uid"}
    config |= {"pack_uid_sha256": made["window_uid_sha256"], "pack_fm_sha256": made["fm_sha256"]}
    config |= {"seeds": {"init": seed, "local_mask": seed + 10, "pack_order": seed + 30}}
    config |= {"parameters": 598_304, "optimizer": {"name": "AdamW", "lr": 1e-3}}
    if name.startswith(WEIGHTED):
        config |= {"pack_attack_families": KEPT, "score_weight_values": [3.518452, 0.867388]}
        config[supp.TOP_UID] = "a" * 64
    return config


def row(supp, value, family):
    """一個存檔的成績，照 ``fm_train.auc_metrics`` 的樣子：藏起來的類別不算。"""
    seen = [n for n in G.CLASSES10.values() if n.removeprefix("masq_") != family]
    one = {"macro_auc": value, "per_class": dict.fromkeys(seen, value)}
    return one | {"components": {"fill": one, "head": one}}


def results(supp, name):
    """一個正確模型的 ``metrics.json``：第 4、5 個存檔同分，選前面的（第 10,941 步）。"""
    family, steps = supp.expected(name)["held_family"], supp.lead.CHECKPOINTS
    held = [n for n in G.CLASSES10.values() if n.removeprefix("masq_") == family]
    dev = {str(s): row(supp, 0.95 if s in steps[3:5] else 0.9, family) for s in steps}
    both = {how: dict.fromkeys(held, {"auc": 0.9}) for how in ("max", "mean")} if held else {}
    loss = [{"step": 12_605, "local_mlm": 0.1, "fm_score_msg": 0.1}]
    found = {"development": dev, "selected_step": steps[3], "held_family_development": both}
    return found | {"loss": loss}


def write_record(supp, root, name):
    module = supp if name in ALL_NEW else supp.final
    record = root / module.ROOT / "inputs" / f"{name}.json"
    write(record, module.describe_inputs(name, root))
    return record


def write_run(supp, root, name, /, drop=(), change=None, **changes):
    """``changes`` 改設定，``drop`` 拿掉欄位，``change`` 改成績檔。"""
    path = root / supp.all_runs()[name]
    config = settings(supp, root, name) | changes
    write(path / "config.json", {k: v for k, v in config.items() if k not in drop})
    metrics = results(supp, name)
    if change:
        change(metrics)
    write(path / "metrics.json", metrics)
    write(path / f"step-{metrics['selected_step']}.pt", "weights")
    write_record(supp, root, name)
    return path


# ---- 訓練前記檔 ----


def test_inputs_records_every_file_the_training_reads(supp, base, monkeypatch, capsys):
    monkeypatch.setattr(supp, "describe_inputs", lambda n, _, d=supp.describe_inputs: d(n, base))
    checked = []
    monkeypatch.setattr(supp.tables_cli, "check_calibration", checked.append)
    to = base / "new-inputs"
    supp.main(["inputs", "--name", ONE, "--to", str(to)])
    found = json.loads((to / f"{ONE}.json").read_text(encoding="utf-8"))
    assert set(found["files"]) == {
        "calibration",
        *(f"shared/{f}" for f in ("manifest.json", "local.npz", "dev.npz")),
        *(f"pack/{f}" for f in ("manifest.json", "windows.npz")),
        *(f"pack/{f}" for f in ("fm_msg_nll.npz", "fm_scores.npz", "labels.npz")),
    }
    assert all(x["sha256"] == supp.retest.sha(Path(x["path"])) for x in found["files"].values())
    assert checked == [found["files"]["calibration"]["sha256"]]
    supp.main(["inputs", "--name", NONE_LEFT, "--to", str(to)])  # 沒有加權：不讀 fm_scores
    less = json.loads((to / f"{NONE_LEFT}.json").read_text(encoding="utf-8"))
    assert set(found["files"]) - set(less["files"]) == {"pack/fm_scores.npz"}
    assert (less["group"], less["seed"]) == (NORMAL, 0)
    supp.main(["inputs", "--name", ONE, "--to", str(to)])
    assert "沒有變" in capsys.readouterr().out
    write(to / f"{ONE}.json", found | {"seed": 1})
    with pytest.raises(SystemExit, match="不一樣"):
        supp.main(["inputs", "--name", ONE, "--to", str(to)])
    for name in ("S1+dense-attack1-M-s0", TABLES_ALL):  # 別的實驗的
        with pytest.raises(SystemExit, match="不是登記的 10 個"):
            supp.main(["inputs", "--name", name, "--to", str(to)])


FILES = {
    "pack/fm_scores.npz": "12/28",
    "pack/labels.npz": "12/28",
    "pack/windows.npz": "12/28",
    "pack/manifest.json": "12/28",
    "pack/fm_msg_nll.npz": "2.3-21",
    "shared/local.npz": "2.3-21",
    "shared/dev.npz": "2.3-21",
    "calibration": "2.3-21",
}


@pytest.mark.parametrize("key", list(FILES))
def test_changed_inputs_stop_the_training_and_the_scoring(supp, base, key):
    path = Path(supp.describe_inputs(ONE, base)["files"][key]["path"])
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    for name in (ONE, NONE_LEFT):
        if (name, key) == (NONE_LEFT, "pack/fm_scores.npz"):  # 這一組不讀它
            assert supp.check_model(base, name)[2] == []
            continue
        with pytest.raises(SystemExit, match=FILES[key]):
            supp.describe_inputs(name, base)
        assert any("輸入檔不對" in x for x in supp.check_model(base, name)[2])


def test_missing_records_stop_the_training(supp, base, monkeypatch):
    monkeypatch.setattr(supp, "RUNS", base)
    (base / supp.lead.ROOT / "inputs/S1+dense-attack1-M-s0.json").unlink()
    with pytest.raises((SystemExit, OSError, ValueError)):
        supp.main(["inputs", "--name", ONE, "--to", str(base / "x")])
    assert not (base / "x").exists()


# ---- 檢查模型 ----


@pytest.mark.parametrize("name", KINDS)
def test_a_correct_model_passes(supp, host, name):
    step, hashes, bad = supp.check_model(host, name)
    assert (step, bad) == (10_941, [])
    assert set(hashes) == {"config_sha256", "metrics_sha256", "checkpoint_sha256"}


COMMON = [  # 75 個都要擋
    ({"group": "S1+score"}, "group："),
    ({"seed": 4}, "seed："),
    ({"size": "S"}, "size："),
    ({"schedule": "J"}, "schedule："),
    ({"steps": 10_557}, "steps："),
    ({"score_from_step": 1}, "score_from_step："),
    ({"checkpoints": [10_557, 12_605]}, "checkpoints："),
    ({"dense": False}, "dense："),
    ({"feat": "msg32"}, "feat："),
    ({"held_family": "accelerator"}, "held_family："),
    ({"local_fill": False}, "local_fill："),
    ({"pack_fill": True}, "pack_fill："),
    ({"shuffle_targets_seed": 2313}, "shuffle_targets_seed："),
    ({"select_scale": "q_align"}, "select_scale："),
    ({"calibration_seed": 2311}, "calibration_seed："),
    ({"smoke": True}, "smoke："),
    ({"commit": "abc"}, "提交編號"),
    ({"commit": "z" * 40}, "提交編號"),
    ({"gpu": "NVIDIA GeForce RTX 2080 Ti"}, "顯示卡"),
    ({"exclude_dev_recordings": ["fuzzing_attack_2"]}, "exclude_dev_recordings："),
    ({"pack": "K/other"}, "pack："),
    ({"pack_uid_sha256": "other"}, "pack_uid_sha256："),
    ({"pack_fm_sha256": "other"}, "pack_fm_sha256："),
    ({"local_uid_sha256": "other"}, "local_uid_sha256："),
    ({"optimizer": {"name": "AdamW", "lr": 1e-4}}, "optimizer："),
    ({"seeds": {"init": 9}}, "seeds："),
    ({"parameters": 1}, "parameters："),
    ({"surprise": 1}, "surprise："),
]
ONLY_WEIGHTED = [
    ({"score_weight": "other"}, "score_weight："),
    ({"score_weight": None}, "score_weight："),
    ({"score_weight_top_windows": 340}, "score_weight_top_windows："),
    ({"score_weight_values": [3.5, 0.86739]}, "score_weight_values："),
    ({"score_weight_values": [0.867388, 3.518452]}, "score_weight_values："),
    ({"score_weight_values": [3.518452]}, "score_weight_values："),
    ({"score_weight_values": None}, "score_weight_values："),
    ({"score_weight_top_uid_sha256": ""}, "score_weight_top_uid_sha256："),
    ({"score_weight_top_uid_sha256": None}, "score_weight_top_uid_sha256："),
    ({"pack_subset": "attack5"}, "pack_subset："),
    ({"pack_windows": 7104}, "pack_windows："),
    ({"pack_attack_windows": 67}, "pack_attack_windows："),
    ({"pack_attack_families": {"fuzzing": 67}}, "加起來是 67"),
    ({"pack_attack_families": {"fuzzing": 68}}, "pack_attack_families："),  # 跟沒加權的不同
]
ONLY_NORMAL = [
    ({"pack_subset": "attack1"}, "pack_subset："),
    ({"pack_subset": None}, "pack_subset："),
    ({"pack_windows": 6817}, "pack_windows："),
    ({"pack_attack_windows": 68}, "pack_attack_windows："),
    ({"pack_attack_families": {}}, "不該有"),
    ({"pack_attack_families": {"fuzzing": 68}}, "不該有"),
    ({"score_weight": "teacher-top"}, "不該有"),
    ({"score_weight": None}, "不該有"),
    ({"score_weight_top_windows": 341}, "不該有"),
    ({"score_weight_values": [3.518452, 0.867388]}, "不該有"),
    ({"score_weight_top_uid_sha256": "a" * 64}, "不該有"),
]
ONLY_FINAL = [
    ({"pack_subset": "attack1"}, "不該有"),
    ({"pack_windows": 8192}, "不該有"),
    ({"score_weight": "teacher-top"}, "不該有"),
    ({"score_weight_top_uid_sha256": "a" * 64}, "不該有"),
]
WRONG = [(n, *x) for n in KINDS for x in COMMON]
WRONG += [(ONE, *x) for x in ONLY_WEIGHTED] + [(NONE_LEFT, *x) for x in ONLY_NORMAL]
WRONG += [(n, *x) for n in FINALS for x in ONLY_FINAL]


def problems(supp, host, name, config=None, metrics=None):
    """用記憶體裡改過的紀錄檢查，不用每一種錯都複製一次資料夾。"""
    config = settings(supp, host, name) if config is None else config
    metrics = results(supp, name) if metrics is None else metrics
    read, run = supp.retest.read_json, host / supp.all_runs()[name]
    swapped = {run / "config.json": config, run / "metrics.json": metrics}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(supp.retest, "read_json", lambda p: swapped[p] if p in swapped else read(p))
        return supp.check_model(host, name)[2]


@pytest.mark.parametrize(("name", "changes", "word"), WRONG)
def test_wrong_settings_are_caught(supp, host, name, changes, word):
    bad = problems(supp, host, name, settings(supp, host, name) | changes)
    # 存檔步數錯，成績的步數和選到的步數也會各報一次；每類窗數加起來不對，跟沒加權的比也會不一樣
    count = 3 if "checkpoints" in changes else 2 if "是 67" in word else 1
    assert len(bad) == count and any(word in x for x in bad)


@pytest.mark.parametrize("name", KINDS)
def test_every_missing_field_is_caught(supp, host, name):
    right = settings(supp, host, name)
    for field in right:
        bad = problems(supp, host, name, {k: v for k, v in right.items() if k != field})
        assert bad, field


def test_held_out_models_must_use_the_pack_without_that_family(supp, host):
    """知識包拿成「全部類型」的，或分數來源拿錯，都要擋。"""
    for name, (source, family) in {
        TABLES_HELD: ("tables", None),
        TEACHER_HELD: ("tables", "max_speedometer"),
        TABLES_ALL: ("teacher", None),
    }.items():
        pack = supp.final.pack_path(source, family, host)
        bad = problems(supp, host, name, settings(supp, host, name) | {"pack": str(pack)})
        assert len(bad) == 1 and bad[0].startswith("pack：")


def edit(name, supp, change):
    metrics = results(supp, name)
    change(metrics)
    return metrics


def test_the_held_out_family_must_not_choose_the_checkpoint(supp, host):
    def everything(m):  # 沒有排除藏起來的那一類
        m["development"] = {s: row(supp, x["macro_auc"], None) for s, x in m["development"].items()}

    def one_step(m):
        m["development"]["10557"] = row(supp, 0.9, None)

    def average(m):  # 類別對，但平均不是這些類別算的
        m["development"]["10557"]["per_class"]["accelerator"] = 0.5

    def component(m):
        m["development"]["10557"]["components"].pop("fill")

    def not_listed(m):
        m["held_family_development"] = {}

    def other_family(m):
        m["held_family_development"]["max"] = {"accelerator": {}}

    for change in (everything, one_step, average, component):
        for name in (TABLES_HELD, TEACHER_HELD):
            bad = problems(supp, host, name, metrics=edit(name, supp, change))
            assert len(bad) == 1 and bad[0].startswith("development"), change.__name__
    for change in (not_listed, other_family):
        bad = problems(supp, host, TABLES_HELD, metrics=edit(TABLES_HELD, supp, change))
        assert len(bad) == 1 and bad[0].startswith("held_family_development")

    def hidden(m):  # 沒藏的模型卻少看一類
        m["development"] = {s: row(supp, 0.9, "fuzzing") for s in m["development"]}
        m["selected_step"] = 10_557

    for name in (ONE, NONE_LEFT, TABLES_ALL):
        assert problems(supp, host, name, metrics=edit(name, supp, hidden))
    # 跟訓練程式同一條規則：masq 的那一類也一起藏
    held = {fm_train.road.ATTACKS[k] for k in fm_train.held_labels("max_speedometer")}
    assert held == set(supp.compare.classes_of("max_speedometer"))


@pytest.mark.parametrize("name", KINDS)
def test_wrong_metrics_are_caught(supp, host, name):
    def wrong_step(m):
        m["selected_step"] = 11_069  # 同分的後面那一個

    def not_kept(m):
        m["development"]["12605"] = row(supp, 0.99, supp.expected(name)["held_family"])
        m["selected_step"] = 12_605  # 選對了，但沒有這個存檔

    def fewer(m):
        m["development"].pop("12605")

    def terms(m):
        m["loss"][-1].pop("fm_score_msg")

    def broken(m):
        m["development"]["10557"].pop("macro_auc")

    words = {wrong_step: "存檔", not_kept: "存檔", fewer: "development", terms: "loss"}
    for change, word in (words | {broken: "缺欄位"}).items():
        bad = problems(supp, host, name, metrics=edit(name, supp, change))
        assert any(word in x for x in bad), change.__name__


@pytest.mark.parametrize("name", KINDS)
def test_recorded_inputs_must_match(supp, base, name):
    record = write_record(supp, base, name)
    found = json.loads(record.read_text(encoding="utf-8"))
    write(record, found | {"seed": 9})
    assert supp.check_model(base, name)[2] == ["訓練前記下的檔跟現在的不一樣"]
    record.unlink()
    assert supp.check_model(base, name)[2] == ["沒有訓練前記下的檔"]
    write_record(supp, base, name)
    assert supp.check_model(base, name)[2] == []
    path = Path(found["files"]["pack/fm_msg_nll.npz"]["path"])
    path.write_text("changed", encoding="utf-8")
    bad = supp.check_model(base, name)[2]
    assert len(bad) == 1 and "輸入檔不對" in bad[0]


def test_plan_needs_every_model_and_one_top_group(supp, base):
    plan = supp.plan_models(base, smoke=True)
    assert list(plan) == [supp.all_runs()[ONE]]
    info = plan[supp.all_runs()[ONE]]
    assert info["step"] == 10_941 and info[supp.TOP_UID] == "a" * 64
    assert info["pack_attack_families"] == KEPT and info["held_family"] is None
    pack = supp.pack_of(base, ONE)
    assert info["pack_sha256"]["labels.npz"] == supp.retest.sha(pack / "labels.npz")
    with pytest.raises(SystemExit, match="沒有 config.json"):
        supp.plan_models(base)
    for name in supp.all_runs():
        if name not in KINDS:
            write_run(supp, base, name)
    plan = supp.plan_models(base)
    assert list(plan) == list(supp.all_runs().values()) and len(plan) == 75
    none = plan[supp.all_runs()[NONE_LEFT]]  # 沒有加權，也沒有留下攻擊窗
    assert none["group"] == NORMAL and not {supp.TOP_UID, "pack_attack_families"} & set(none)
    held = plan[supp.all_runs()[TABLES_HELD]]
    assert (held["score_source"], held["held_family"], held["seed"]) == ("tables", "fuzzing", 1)
    write_run(supp, base, f"{WEIGHTED}-M-s3", **{supp.TOP_UID: "b" * 64})
    with pytest.raises(SystemExit, match="各個種子"):
        supp.plan_models(base)
    write_run(supp, base, f"{WEIGHTED}-M-s3")
    for name in (TEACHER_HELD, NONE_LEFT):  # 缺一個就停
        shutil.rmtree(base / supp.all_runs()[name])
        with pytest.raises(SystemExit, match=re.escape(name)):
            supp.plan_models(base)


def test_nothing_to_score_stops(supp, tmp_path):
    with pytest.raises(SystemExit, match="還沒有練好"):
        supp.plan_models(tmp_path, smoke=True)


def recording(name, clean, step):
    """一段假的錄製：前 ``clean`` 窗是正常窗，每條訊息隔 ``step`` 秒，從第 1,000 秒開始。"""
    ts = 1000 + step * np.arange(128 * (clean + 9) + 5)
    return SimpleNamespace(name=f"{name}#0", frames=SimpleNamespace(ts=ts))


STEPS = dict(zip(helper.CLEAN, (0.001, 0.002, 0.003, 0.004), strict=True))


def test_scoring_goes_through_the_mock_exam_filter(supp, tmp_path, monkeypatch):
    """假的 torch 那一邊：交給模型打分的窗，一定先經過 ``keep_only_mock``，沒有考卷的窗。"""
    lock, read = {"calibration_sha256": "c", "runs": [1]}, supp.retest.read_json
    monkeypatch.setattr(
        supp.retest, "read_json", lambda p: read(p) if tmp_path in Path(p).parents else lock
    )
    monkeypatch.setattr(supp.retest, "sha", lambda p: "sha")
    info = {"step": 7}
    monkeypatch.setattr(supp, "plan_models", lambda base, smoke: {"run": info})
    calls, seen = {}, []

    def load_inputs(rr, calibration, lock, smoke):
        calls["smoke"] = smoke
        sets = {k: k for k in ("cal_a", "cal_b", "dev", "test")}
        sets |= {f"rec|{n}": n for n in helper.CLEAN}
        sets |= {"rec|max_speedometer_attack_2_masquerade": "exam"}
        return {"dev_label": np.arange(3), "test_label": np.arange(4)}, sets, "vocab"

    monkeypatch.setattr(supp.retest, "load_inputs", load_inputs)
    index = {n: (np.arange(c), c + 9) for n, c in helper.CLEAN.items()}
    monkeypatch.setattr(supp.mock, "clean_index", lambda context, meta: index)

    def score_windows(model, x, device, head, fill):
        seen.append(x)
        return {"fill": np.zeros(1), "head": np.zeros(1)}

    segments = [recording(n, c, STEPS[n]) for n, c in helper.CLEAN.items()]
    segments.append(recording("max_speedometer_attack_2_masquerade", 5, 0.5))  # 考卷的
    context = SimpleNamespace(segments=segments)
    cuda = SimpleNamespace(empty_cache=lambda: None)
    fake = SimpleNamespace(
        verify=lambda lock: calls.update(verified=lock["runs"]),
        sft=SimpleNamespace(META=Path("meta")),
        data=SimpleNamespace(RoadWindows=SimpleNamespace(load=lambda: context)),
        torch=SimpleNamespace(device=lambda x: x, cuda=cuda),
        load=lambda path, step, vocab, device: (step, True, True),
        fm_train=SimpleNamespace(score_windows=score_windows),
    )
    monkeypatch.setitem(sys.modules, "student_rerun_eval", fake)
    out = tmp_path / "out"
    supp.main(["score", "--out", str(out)])
    assert calls == {"smoke": True, "verified": []}  # test 的位置放的是模擬考的窗
    assert set(seen) == {"cal_a", "cal_b", "dev", *helper.CLEAN}
    plan = read(out / "result.json")
    assert plan["smoke"] is False and plan["runs"] == {"run": info}
    with np.load(out / "scores/run.npz") as z:
        assert f"rec|{list(helper.CLEAN)[0]}|head" in z.files and "test|head" not in z.files
    clean = {f"clean|{n}|{x}" for n in helper.CLEAN for x in ("index", "total")}
    with np.load(out / "windows.npz") as z:  # 跟舊的資料夾一樣，沒有多出時間
        assert set(z.files) == {"dev_label", *clean}
    # 起訖時間：只有正常窗，另外存一個檔
    with np.load(out / "clean-times.npz") as z:
        times = dict(z)
    assert set(times) == {f"{n}|{x}" for n in helper.CLEAN for x in ("start", "end")}
    for n, count in helper.CLEAN.items():
        assert times[f"{n}|start"] == pytest.approx(128 * STEPS[n] * np.arange(count))
        assert times[f"{n}|end"] - times[f"{n}|start"] == pytest.approx([127 * STEPS[n]] * count)
    # 中斷以後接著跑：時間一樣就繼續，不一樣就停
    (out / "result.json").unlink()
    supp.main(["score", "--out", str(out)])
    (out / "result.json").unlink()
    segments[0].frames.ts = segments[0].frames.ts * 2
    with pytest.raises(SystemExit, match="時間不一樣"):
        supp.main(["score", "--out", str(out)])
    assert not (out / "result.json").exists()


def test_times_belong_to_the_same_windows_as_the_mock_exam(supp):
    """真的 ``clean_index``：有注入的窗、快到攻擊的窗、最後不滿的窗，時間都不會存進去。"""
    segments = []
    for name, count in helper.CLEAN.items():
        one = recording(name, count, 0.01)
        one.frames.injected = np.zeros(len(one.frames.ts), bool)
        segments.append(one)
    # 第 count 窗的結尾離攻擊開始不到 1 秒，前面的都超過
    start = {n: 1.28 * (c + 1) + 0.5 for n, c in helper.CLEAN.items()}
    meta = {n: {"injection_interval": [t, t + 5]} for n, t in start.items()}
    context = SimpleNamespace(segments=segments)
    times = supp.window_times(context, supp.mock.clean_index(context, meta))
    for n, count in helper.CLEAN.items():
        assert len(times[f"{n}|end"]) == count and times[f"{n}|end"].max() < start[n] - 1


# ---- 報表的數字，用手算的小例子 ----


def model(tpr1=0.5, own=0.5, fpr=0.02, auroc=0.9, alarms=(1, 2, 3, 4), classes=None, at=(1, 1)):
    per_class = {
        n: {"tpr_at_fpr1": tpr1, "tpr_own": own, "auroc": auroc} | (classes or {}).get(n, {})
        for n in G.CLASSES10.values()
    }
    found = {"tpr10_at_fpr1": tpr1, "tpr10_own": own, "fpr_own": fpr, "auroc10": auroc}
    found |= {"threshold_fpr1": at[0], "threshold_own": at[1]}
    return found | {"alarms": dict(zip(helper.CLEAN, alarms, strict=True)), "per_class": per_class}


def test_pair_by_hand(supp):
    first = {s: {"x": v} for s, v in enumerate((0.5, 0.6, 0.7, 0.8, 0.9))}
    second = {s: {"x": 0.4} for s in (4, 3, 2, 1, 0)}
    found = supp.pair(first, second, "x")
    assert found["first"] == [0.5, 0.6, 0.7, 0.8, 0.9] and found["second"] == [0.4] * 5
    ci = found["diff"]  # 前 減 後：0.1～0.5，平均 0.3，樣本標準差 √0.025
    half = 2.776 * 0.025**0.5 / 5**0.5
    assert ci["diffs"] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert (ci["mean"], ci["low"], ci["high"]) == pytest.approx((0.3, 0.3 - half, 0.3 + half))
    assert supp.pair(second, first, "x")["diff"]["mean"] == pytest.approx(-0.3)
    with pytest.raises(SystemExit):
        supp.pair(first, {s: second[s] for s in range(4)}, "x")


def test_countermeasure_has_two_verdicts(supp):
    plain, full = {s: model(0.5) for s in range(5)}, {s: model(0.95, auroc=0.99) for s in range(5)}
    better = {s: model(0.6 + 0.01 * s, own=0.3, fpr=0.5, alarms=(9, 9, 9, 9)) for s in range(5)}
    found = supp.countermeasure(better, plain, full)
    assert found["verdict"] == "支持"  # 只看誤報 1% 的偵測率，別的變差也不影響
    main = found["weighted_minus_plain"]["tpr10_at_fpr1"]
    assert main["diff"]["diffs"] == pytest.approx([0.10, 0.11, 0.12, 0.13, 0.14])
    assert found["weighted_minus_plain"]["tpr10_own"]["diff"]["mean"] == pytest.approx(-0.2)
    gap = found["report_only"]["full_minus_weighted"]
    assert gap["tpr10_at_fpr1"]["diff"]["diffs"] == pytest.approx([0.35, 0.34, 0.33, 0.32, 0.31])
    assert gap["auroc10"]["diff"]["mean"] == pytest.approx(0.09)
    # 平均變好，但有一次變差很多：區間包含 0
    mixed = {s: model(0.2 if s == 0 else 0.7) for s in range(5)}
    for weighted in (mixed, plain, {s: model(0.4) for s in range(5)}):
        found = supp.countermeasure(weighted, plain, full)
        assert found["verdict"] == "沒有確立幫助"
    assert supp.countermeasure(mixed, plain, full)["weighted_minus_plain"]["tpr10_at_fpr1"]["diff"][
        "mean"
    ] == pytest.approx(0.1)
    with pytest.raises(SystemExit):
        supp.countermeasure({s: better[s] for s in range(4)}, plain, full)


def test_countermeasure_report_only_numbers(supp):
    plain, full = {s: model() for s in range(5)}, {s: model(0.9) for s in range(5)}
    fuzz = {"fuzzing": {"tpr_at_fpr1": 0.8, "tpr_own": 0.9}}
    weighted = {s: model(alarms=(s, 0, 0, 1), classes=fuzz) for s in range(5)}
    only = supp.countermeasure(weighted, plain, full)["report_only"]
    alarms = only["false_alarms"]["weighted"]
    names = list(helper.CLEAN)
    assert alarms[names[0]] == {"alarms": 10, "windows": 765, "rate": 10 / 765}  # 153 × 5
    assert alarms["合計"] == {"alarms": 15, "windows": 7540, "rate": 15 / 7540}
    assert only["false_alarms"]["plain"]["合計"]["alarms"] == 50
    per_seed = only["false_alarms_per_seed"]
    assert per_seed["weighted"][names[0]] == [0, 1, 2, 3, 4]
    assert per_seed["weighted"][names[3]] == [1] * 5 and per_seed["plain"][names[2]] == [3] * 5
    row = only["per_class"]["fuzzing"]
    assert row["tpr_at_fpr1"]["diff"]["mean"] == pytest.approx(0.3)
    assert row["tpr_own"]["diff"]["mean"] == pytest.approx(0.4)
    assert row["tpr_at_fpr1"]["full"] == [0.9] * 5 and len(only["per_class"]) == 10


def test_thresholds_before_and_after_weighting(supp):
    plain = {s: model(at=(1.0, 0.9)) for s in range(5)}
    weighted = {s: model(at=(1.0 + 0.1 * s, 0.8)) for s in range(5)}
    found = supp.countermeasure(weighted, plain, plain)["report_only"]["thresholds"]
    assert found["threshold_fpr1"]["first"] == pytest.approx([1.0, 1.1, 1.2, 1.3, 1.4])
    assert found["threshold_fpr1"]["diff"]["mean"] == pytest.approx(0.2)  # 正的＝被墊高
    assert found["threshold_own"]["diff"]["diffs"] == pytest.approx([-0.1] * 5)


def test_threshold_values_come_from_the_fused_scores(supp):
    z = helper.fake(np.random.default_rng(9), 3, 0)
    found = supp.numbers(z, helper.INDEX, helper.LABEL)
    lo, hi = np.quantile(z["cal_a|fill"], [0.5, 0.99])
    normal = [(z[f"rec|{n}|fill"][:c] - lo) / (hi - lo) for n, c in helper.CLEAN.items()]
    at1 = np.sort(np.concatenate(normal))[-16]
    assert found["threshold_fpr1"] == pytest.approx(at1)
    attack = (z["dev|fill"][helper.LABEL == 6] - lo) / (hi - lo)
    assert found["per_class"]["fuzzing"]["tpr_at_fpr1"] == (attack > at1).mean()
    own = np.quantile((z["cal_b|fill"] - lo) / (hi - lo), 0.99)
    assert found["threshold_own"] == pytest.approx(own)


def test_no_attack_has_three_verdicts(supp):
    """5 個差是 0.10～0.14：平均 0.12，樣本標準差 √0.00025，半個區間 0.0196。"""
    none = {s: model(0.5, own=0.4, fpr=0.01, alarms=(0, 0, 0, 1)) for s in range(5)}
    better = {s: model(0.6 + 0.01 * s, own=0.3, fpr=0.5) for s in range(5)}
    found = supp.no_attack(better, none)
    ci = found["normal_minus_S1"]["tpr10_at_fpr1"]["diff"]
    half = 2.776 * 0.00025**0.5 / 5**0.5
    assert ci["diffs"] == pytest.approx([0.10, 0.11, 0.12, 0.13, 0.14])
    assert (ci["low"], ci["high"]) == pytest.approx((0.12 - half, 0.12 + half))
    assert found["verdict"] == "支持"  # 別的指標變差，不影響
    assert found["normal_minus_S1"]["tpr10_own"]["diff"]["mean"] == pytest.approx(-0.1)
    assert found["report_only"]["false_alarms"]["normal"]["合計"]["alarms"] == 50
    assert found["report_only"]["false_alarms"]["S1"]["合計"]["alarms"] == 5
    assert found["report_only"]["per_class"]["fuzzing"]["tpr_own"]["diff"]["mean"] < 0
    worse = supp.no_attack({s: model(0.4 - 0.01 * s) for s in range(5)}, none)
    assert worse["verdict"] == "反而比較差"
    ci = worse["normal_minus_S1"]["tpr10_at_fpr1"]["diff"]
    assert ci["high"] == pytest.approx(-0.12 + half)
    # 平均高 0.1 或低 0.1，但有一次差很多；還有完全一樣：區間都包含 0
    for sign in (1, -1):
        mixed = {s: model(0.5 + sign * (-0.3 if s == 0 else 0.2)) for s in range(5)}
        found = supp.no_attack(mixed, none)
        assert found["verdict"] == "看不出差別"
        mean = found["normal_minus_S1"]["tpr10_at_fpr1"]["diff"]["mean"]
        assert mean == pytest.approx(sign * 0.1)
    assert supp.no_attack(none, none)["verdict"] == "看不出差別"
    with pytest.raises(SystemExit):
        supp.no_attack({s: better[s] for s in range(4)}, none)


def test_alarms_per_minute_by_hand(supp):
    """正常窗長 0.06 秒，每分鐘 1,000 窗；第一檔長 0.12 秒，每分鐘 500 窗。"""
    first, *others = helper.CLEAN
    lengths = {n: np.full(helper.CLEAN[n], 0.06) for n in others}
    lengths[first] = np.full(153, 0.12)
    lengths[first][:20] = 9.0  # 少數很長的窗不影響中位數
    two = {0: {"alarms": dict(zip(helper.CLEAN, (3, 0, 0, 12), strict=True))}}
    two[1] = {"alarms": dict(zip(helper.CLEAN, (6, 0, 0, 0), strict=True))}
    found = supp.per_minute(lengths, {"x": two})
    window = found["window"]
    assert window[first] == {
        "windows": 153,
        "median_seconds": 0.12,
        "per_minute": pytest.approx(500),
    }
    assert window["合計"]["windows"] == 1508
    assert window["合計"]["median_seconds"] == 0.06  # 全部窗的中位數，不是 4 個中位數的平均
    rows = found["models"]["x"]["files"]
    assert rows[first]["alarms_per_minute"] == pytest.approx(500 * 9 / 306)  # 兩次，各 153 窗
    assert rows["合計"]["alarms_per_minute"] == pytest.approx(1000 * 21 / 3016)
    assert rows[others[0]]["alarms_per_minute"] == 0 and found["models"]["x"]["runs"] == 2


def test_exposure_by_hand(supp):
    """10 窗、最高 2 窗、攻擊 3 窗：高權重 0.88，低權重 1.03。"""
    assert supp.exposure(0, 3, 10, 2) == pytest.approx(3 * 1.03 / 10)
    assert supp.exposure(2, 3, 10, 2) == pytest.approx((2 * 0.88 + 1.03) / 10)
    # 登記的例子：68 個攻擊窗全部在最高 341 窗裡，也只到 3.5%
    assert supp.exposure(68, 68, 6817, 341) == pytest.approx(68 * 3.51845 / 6817, abs=1e-6)
    assert round(100 * supp.exposure(68, 68, 6817, 341), 1) == 3.5
    assert supp.exposure(341, 341, 6817, 341) == pytest.approx(0.176)


def test_held_out_averages_six_families_before_subtracting(supp):
    """``correlated_signal`` 的注入和偽裝先平均，再把 6 類平均，再同種子相減。"""

    def sources(rates):
        """rates[類別] = (注入, 偽裝)；別的類別故意填 0，用到就會算錯。"""
        out = {}
        for f, (plain, masq) in rates.items():
            classes = {f: {"tpr_at_fpr1": plain}, f"masq_{f}": {"tpr_at_fpr1": masq}}
            out[f] = {s: model(0.0, classes=classes) for s in range(5)}
        return out

    teacher = sources(dict(zip(FAMILIES, [(1.0, 0.6), *[(0.5, 0.5)] * 5], strict=True)))
    tables = sources(dict(zip(FAMILIES, [(0.2, 0.2), *[(0.4, 0.4)] * 5], strict=True)))
    tables["fuzzing"][3] = model(1.0)  # 種子 3 的 fuzzing 特別好
    both = {("teacher", f): m for f, m in teacher.items()}
    both |= {("tables", f): m for f, m in tables.items()}
    none = {s: model(0.1 * s) for s in range(5)}
    found = supp.held_out(both, none)
    first = (0.8 + 5 * 0.5) / 6
    second = [(0.2 + 5 * 0.4) / 6] * 5
    second[3] = (0.2 + 4 * 0.4 + 1.0) / 6
    assert found["per_seed"]["teacher"] == pytest.approx([first] * 5)
    assert found["per_seed"]["tables"] == pytest.approx(second)
    assert found["per_seed"]["S1"] == pytest.approx([0, 0.1, 0.2, 0.3, 0.4])
    diffs = [first - x for x in second]
    ci = found["pairs"]["teacher-tables"]["diff"]
    half = 2.776 * np.std(diffs, ddof=1) / np.sqrt(5)
    assert ci["diffs"] == pytest.approx(diffs)
    assert (ci["low"], ci["high"]) == pytest.approx((np.mean(diffs) - half, np.mean(diffs) + half))
    assert found["pairs"]["teacher-S1"]["diff"]["mean"] == pytest.approx(first - 0.2)
    assert found["pairs"]["tables-S1"]["diff"]["mean"] == pytest.approx(np.mean(second) - 0.2)
    one = found["families"]["correlated_signal"]["teacher-tables"]
    assert one["first"] == pytest.approx([0.8] * 5) and one["diff"]["mean"] == pytest.approx(0.6)
    assert found["per_seed_and_family"]["tables"]["3"]["fuzzing"] == 1.0
    assert set(found["pairs"]) == {"teacher-tables", "teacher-S1", "tables-S1"}
    del both["tables", "fuzzing"][4]
    with pytest.raises(SystemExit, match="fuzzing"):
        supp.held_out(both, none)


def test_rehearsal_directions(supp):
    base = {
        "S1+dense": {s: model(0.9, 0.8, 0.03, 0.99) for s in range(5)},
        "C": {s: model(0.95, 0.99, 0.28, 0.995) for s in range(5)},
        "S1": {s: model(0.5, 0.4, 0.01, 0.93) for s in range(5)},
    }
    found = supp.rehearsal(base)
    means = {k: v["diff"]["mean"] for k, v in found.items() if k != "note"}
    assert means == pytest.approx(
        {
            "auroc10_vs_C": -0.005,
            "auroc10_vs_S1": 0.06,
            "tpr10_at_fpr1_vs_S1": 0.4,
            "tpr10_own_vs_S1": 0.4,
            "fpr_own_vs_C": -0.25,
        }
    )


def test_one_score_alone_uses_its_own_alignment_and_threshold(supp):
    rng = np.random.default_rng(7)
    z = helper.fake(rng, 3, 0)
    for k in [k for k in z if k.endswith("|head")]:  # 分數頭換一份，刻度也不同
        z[k] = 50 + 10 * (z[k] + rng.normal(size=len(z[k])))
    found = supp.component_numbers(z, helper.INDEX, helper.LABEL)
    assert set(found) == {"head", "fill", "max"}
    for c in ("head", "fill"):
        lo, hi = np.quantile(z[f"cal_a|{c}"], [0.5, 0.99])
        own = np.quantile((z[f"cal_b|{c}"] - lo) / (hi - lo), 0.99)
        normal = np.concatenate([z[f"rec|{n}|{c}"][:k] for n, k in helper.CLEAN.items()])
        normal, dev = (normal - lo) / (hi - lo), (z[f"dev|{c}"] - lo) / (hi - lo)
        at1 = np.sort(normal)[-16]  # 1,508 窗最多讓 15 窗超過
        assert (normal > at1).sum() == 15
        attacks = [dev[helper.LABEL == k] for k in G.CLASSES10]
        assert found[c]["threshold_own"] == pytest.approx(own)
        assert found[c]["fpr_own"] == pytest.approx((normal > own).mean())
        assert found[c]["tpr10_own"] == pytest.approx(np.mean([(x > own).mean() for x in attacks]))
        want = np.mean([(x > at1).mean() for x in attacks])
        assert found[c]["tpr10_at_fpr1"] == pytest.approx(want)
    both = supp.mock.metrics(supp.mock.fused_scores(z, helper.INDEX), helper.LABEL)
    assert found["max"] == both
    with pytest.raises(SystemExit):
        only = {k: v for k, v in z.items() if k.endswith("fill")}
        supp.component_numbers(only, helper.INDEX, helper.LABEL)


# ---- 從頭到尾 ----


@pytest.fixture(scope="module")
def pack(supp, tmp_path_factory):
    """8,192 窗、攻擊 1,443 窗的假知識包，和自己算出來該有的答案。"""
    folder, rng = tmp_path_factory.mktemp("pack"), np.random.default_rng(4)
    uids = rng.permutation(8192) + 1000
    attack = rng.permutation(np.arange(8192) < 1443)
    family = np.where(attack, rng.choice(["fuzzing", "accelerator"], 8192), "normal")
    score = (rng.normal(size=8192) + 1.5 * attack).astype(np.float32)
    np.savez(folder / "fm_scores.npz", window_uid=uids, score_top5=score, teacher_seen=attack)
    np.savez(
        folder / "labels.npz",
        window_uid=uids,
        is_attack=attack,
        family=family,
        recording_group=family,
    )
    normal, attacks = np.flatnonzero(~attack), np.flatnonzero(attack)
    picked = np.random.default_rng(2315).choice(attacks, 68, replace=False)
    keep = np.sort(np.concatenate([normal, picked]))
    top = keep[np.argsort(-score[keep], kind="stable")[:341]]
    count = {f: int((family[picked] == f).sum()) for f in ("accelerator", "fuzzing")}
    in_top = {f: int((family[top] == f).sum()) for f in count}
    digest = data.uid_digest(uids[np.sort(top)])
    return {"folder": folder, "kept": count, "in_top": in_top, "digest": digest}


# (攻擊窗, 攻擊開始前)
SHAPES = {WEIGHTED: (6, 0), NORMAL: (4, 0), "tables": (3, 0), "teacher": (4, 0)}
EARLY = (f"{WEIGHTED}-M-s2", TABLES_HELD)


def write_supp(supp, folder, pack, label=helper.LABEL, skip=None, shapes=SHAPES):
    (folder / "scores").mkdir(parents=True)
    clean = {f"clean|{n}|index": i for n, i in helper.INDEX.items()}
    np.savez(folder / "windows.npz", dev_label=label, **clean)
    rng, saved, runs = np.random.default_rng(8), {}, {}
    hashes = {f: supp.retest.sha(pack["folder"] / f) for f in ("fm_scores.npz", "labels.npz")}
    for name, run in supp.all_runs().items():
        if name == skip:
            continue
        info = supp.identity(name)
        kind = info["group"] if name in ALL_NEW else info["score_source"]
        path = folder / supp.retest.score_file(run)
        np.savez(path, **helper.fake(rng, *shapes[kind]))
        saved[run] = supp.retest.sha(path)
        runs[run] = info | {"step": 10_557 if name in EARLY else 11_069}
        if kind == WEIGHTED:
            runs[run] |= {"pack_attack_families": pack["kept"], supp.TOP_UID: pack["digest"]}
            runs[run]["pack_sha256"] = hashes
    write(folder / "scores.json", saved)
    write(folder / "result.json", {"smoke": False, "runs": runs})
    write_times(folder)


def write_times(folder, **changes):
    """每一窗長 127 × 每條訊息的間隔。"""
    times = {}
    for n, count in helper.CLEAN.items():
        times[f"{n}|start"] = 128 * STEPS[n] * np.arange(count)
        times[f"{n}|end"] = times[f"{n}|start"] + 127 * STEPS[n]
    np.savez(folder / "clean-times.npz", **(times | changes))


@pytest.fixture(scope="module")
def folders(supp, pack, tmp_path_factory):
    root = tmp_path_factory.mktemp("scores")
    helper.write_scores(supp.mock, root / "base")
    plan = json.loads((root / "base/result.json").read_text(encoding="utf-8"))
    steps = {run: {"step": 10_557 if g == "S1" else 12_605} for (g, *_), run in all_base(supp)}
    write(root / "base/result.json", plan | {"runs": steps})
    lead_helper.write_scores(supp.why, root / "why", lead_helper.WHY_SHAPES, 5)
    lead_helper.write_scores(supp.lead, root / "lead", lead_helper.SHAPES, 6)
    write_supp(supp, root / "supp", pack)
    return root


def all_base(supp):
    return supp.mock.all_runs().items()


def arguments(root, pack, out, **changes):
    paths = {k: root / k for k in ("supp", "lead", "why", "base")}
    paths |= {"pack": pack["folder"], "out": out}
    return ["report", *(x for k, v in (paths | changes).items() for x in (f"--{k}", str(v)))]


def keys_of(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from keys_of(v)
    elif isinstance(value, list):
        for v in value:
            yield from keys_of(v)


@pytest.fixture(scope="module")
def reported(supp, folders, pack, tmp_path_factory):
    out = tmp_path_factory.mktemp("report") / "out"
    supp.main(arguments(folders, pack, out))
    text = (out / "README.md").read_text(encoding="utf-8")
    return json.loads((out / "result.json").read_text(encoding="utf-8")), text, out


def test_report_reads_the_right_models(supp, folders, reported):
    result, _, _ = reported
    base = supp.mock.by_group(*supp.mock.load_scores(folders / "base"))
    plain = supp.lead.load_scores(folders / "lead")[0]
    before = supp.why.load_scores(folders / "why")[0]
    models = supp.load_scores(folders / "supp")[0]
    one, key = result["一"], "tpr10_at_fpr1"
    assert one["verdict"] == "支持"
    main = one["weighted_minus_plain"][key]
    assert main["first"] == [models[f"{WEIGHTED}-M-s{s}"][key] for s in range(5)]
    assert main["second"] == [plain["S1+dense-attack1", s][key] for s in range(5)]
    gap = one["report_only"]["full_minus_weighted"][key]
    assert gap["first"] == [base["S1+dense"][s][key] for s in range(5)]
    two = result["一之二"]["normal_minus_S1"][key]
    assert result["一之二"]["verdict"] == "支持"
    assert two["first"] == [models[f"{NORMAL}-M-s{s}"][key] for s in range(5)]
    assert two["second"] == [base["S1"][s][key] for s in range(5)]
    at1 = one["report_only"]["thresholds"]["threshold_fpr1"]
    assert at1["first"] == [models[f"{WEIGHTED}-M-s{s}"]["threshold_fpr1"] for s in range(5)]
    own = one["report_only"]["thresholds"]["threshold_own"]
    assert own["second"] == [plain["S1+dense-attack1", s]["threshold_own"] for s in range(5)]
    # 二甲：種子 0～4 來自 2.3-19，5～9 來自 2.3-20；取大的跟原本的數字一樣
    for group in ("S1+dense", "main-dense"):
        found = result["二甲"][group]
        assert list(found) == [str(s) for s in range(10)]
        want = [base[group][s] if s < 5 else before[group, s] for s in range(10)]
        assert [x["max"] for x in found.values()] == want
        assert all(set(x) == {"head", "fill", "max"} for x in found.values())
    assert result["二乙"]["auroc10_vs_C"]["second"] == [base["C"][s]["auroc10"] for s in range(5)]
    first = result["二丁"]["B1"][key]
    assert first["first"] == [base["S1+dense"][s][key] for s in range(5)]
    assert first["second"] == [models[f"T-S1+dense-M-s{s}"][key] for s in range(5)]
    seeds = result["二丁"]["B2"]["per_seed_and_family"]
    m = models[TABLES_HELD]["per_class"]
    assert seeds["tables"]["1"]["fuzzing"] == m["fuzzing"]["tpr_at_fpr1"]
    m = models[TEACHER_HELD]["per_class"]
    both = [m[n]["tpr_at_fpr1"] for n in ("max_speedometer", "masq_max_speedometer")]
    assert seeds["teacher"]["2"]["max_speedometer"] == pytest.approx(np.mean(both))
    m = base["S1"][4]["per_class"]["accelerator"]["tpr_at_fpr1"]
    assert seeds["S1"]["4"]["accelerator"] == m
    assert len(result["models"]) == 75
    assert result["script_sha256"] == supp.retest.sha(SCRIPTS / "student_supplement.py")


def test_every_cell_of_the_attack_shares(supp, folders, reported):
    result, text, _ = reported
    base = supp.mock.by_group(*supp.mock.load_scores(folders / "base"))
    old = supp.lead.load_scores(folders / "lead")[0]
    new = supp.load_scores(folders / "supp")[0]
    want = {
        "0%": [new[f"{NORMAL}-M-s{s}"] for s in range(5)],
        "1%": [old["S1+dense-attack1", s] for s in range(5)],
        "1%，加權": [new[f"{WEIGHTED}-M-s{s}"] for s in range(5)],
        "5%": [old["S1+dense-attack5", s] for s in range(5)],
        "17.6%，整份": [base["S1+dense"][s] for s in range(5)],
    }
    found = {title.split("（")[0]: x for title, x in result["攻擊比例"].items()}
    assert list(found) == list(want)
    section = text.split("## 知識包裡攻擊佔多少")[1].split("## 二、")[0]
    for (title, row), models in zip(result["攻擊比例"].items(), want.values(), strict=True):
        means = {k: np.mean([m[k] for m in models]) for k in supp.KEYS}
        assert row == {"runs": 5} | {k: pytest.approx(v) for k, v in means.items()}
        cells = [f"{100 * v:.1f}%" for k, v in means.items() if k != "auroc10"]
        line = " | ".join([title, "5", *cells, f"{means['auroc10']:.4f}"])
        assert f"| {line} |" in section
    assert len({x["tpr10_at_fpr1"] for x in found.values()}) >= 3  # 真的來自不同的組


def test_alarms_per_minute_in_the_report(supp, folders, reported):
    result, text, _ = reported
    found, first = result["二戊"], list(helper.CLEAN)[0]
    assert found["window"][first]["median_seconds"] == pytest.approx(0.127)
    lengths = np.repeat([127 * STEPS[n] for n in helper.CLEAN], list(helper.CLEAN.values()))
    middle = np.median(lengths)
    assert found["window"]["合計"]["median_seconds"] == pytest.approx(middle)
    dense, none, teacher = found["models"].values()
    assert (dense["runs"], none["runs"], teacher["runs"]) == (10, 5, 1)
    ten = [x["max"]["fpr_own"] for x in result["二甲"]["S1+dense"].values()]
    rate = dense["files"]["合計"]["alarms_per_minute"]
    assert rate == pytest.approx(60 / middle * np.mean(ten))
    base = supp.mock.by_group(*supp.mock.load_scores(folders / "base"))["S1"]
    five = np.mean([base[s]["fpr_own"] for s in range(5)])
    assert none["files"]["合計"]["alarms_per_minute"] == pytest.approx(60 / middle * five)
    # 老師模型：2.3-19 登記的 3、8、2、47 窗，合計 60 窗
    assert [x["alarms"] for x in teacher["files"].values()] == [3, 8, 2, 47, 60]
    assert teacher["files"][first]["alarms_per_minute"] == pytest.approx(60 / 0.127 * 3 / 153)
    assert teacher["files"]["合計"]["rate"] == 60 / 1508
    assert "每一窗各自判一次、沒有做連續幾窗才報的後處理" in text
    assert "這次沒有重算" in text and f"| {60 / 0.127 * 3 / 153:.2f} |" in text


def test_report_looks_back_at_the_top_windows(supp, pack, reported):
    result, text, _ = reported
    after = result["一"]["afterwards"]
    k = sum(pack["in_top"].values())
    assert 0 < k < 68 and after["attack_in_top"] == k
    assert {f: x["in_top"] for f, x in after["families"].items()} == pack["in_top"]
    assert {f: x["kept"] for f, x in after["families"].items()} == pack["kept"]
    want = (k * 3.51845 + (68 - k) * 0.86739) / 6817
    assert after["attack_share_of_weight"] == pytest.approx(want, abs=1e-7)
    assert after["attack_share_of_windows"] == 68 / 6817
    assert after["note"] == "事後看的，不能拿來改切點" and "事後看的，不能拿來改切點" in text
    assert f"| 合計 | 68 | {k} |" in text and "只有 3.51%" in text


def test_report_lists_selected_steps(reported):
    result, text, _ = reported
    steps, early = result["二丙"]["steps"], result["二丙"]["at_step_10557"]
    assert sum(len(x) for x in steps.values()) == 75 + 20
    assert steps[NORMAL] == dict.fromkeys("01234", 11_069)
    assert steps["S1+dense"] == dict.fromkeys("01234", 12_605)
    assert steps["S1+dense-held-fuzzing"]["1"] == 11_069
    assert set(early) == {*EARLY, *(f"S1-M-s{s}" for s in range(5))}
    assert text.count("**10,557** ◀") == 7


def test_only_the_two_experiments_are_judged(supp, reported):
    result, text, _ = reported
    assert [k for k in keys_of(result) if k in ("verdict", "ok")] == ["verdict"] * 2
    assert text.count("**支持**") == 2
    head, rest = text.split("### 只報的數字")
    middle, rest = rest.split("## 一之二、")
    second, rest = rest.split("### 一之二只報的數字")
    assert "**支持**" in head and "**支持**" in second and "## 二、" in rest
    assert "控制比例的實驗，不是不用標籤的做法" in second
    assert [w for w in JUDGED if w in middle + rest] == []
    assert not re.search(r"\| (過|沒過|是|否) \|", text)
    assert "模擬考是拿來挑存檔的，偏樂觀，只是預演" in rest and "正式判定只看期末考" in rest
    values = json.dumps(
        {k: v for k, v in result.items() if k not in ("一", "一之二")}, ensure_ascii=False
    )
    assert [w for w in JUDGED if w in values] == []
    assert "報文" not in text and "nan" not in text
    for section in ("### 甲", "### 乙", "### 丙", "### 丁", "### 戊"):
        assert section in rest


def test_no_help_is_written_as_a_limit(supp, folders, pack, tmp_path, capsys):
    same = SHAPES | dict.fromkeys((WEIGHTED, NORMAL), lead_helper.SHAPES["S1+dense-attack1"])
    write_supp(supp, tmp_path / "supp", pack, shapes=same)
    supp.main(arguments(folders, pack, tmp_path / "out", supp=tmp_path / "supp"))
    text = (tmp_path / "out/README.md").read_text(encoding="utf-8")
    assert "**沒有確立幫助**：照實寫成限制" in text and "**支持**" not in text
    assert "**看不出差別**：區間包含 0" in text
    assert text == capsys.readouterr().out[:-1]


def test_report_stops_on_wrong_input(supp, folders, pack, reported, tmp_path):
    out = tmp_path / "out"

    def stops(match, **changes):
        with pytest.raises(SystemExit, match=match):
            supp.main(arguments(folders, pack, out, **changes))
        assert not out.exists()

    with pytest.raises(SystemExit, match="不覆蓋"):
        supp.main(arguments(folders, pack, reported[2]))
    write_supp(supp, tmp_path / "label", pack, label=np.roll(helper.LABEL, 1))
    stops("dev_label 的內容不同", supp=tmp_path / "label")
    write_supp(supp, tmp_path / "fewer", pack, skip=TEACHER_HELD)
    stops("不是 75 個模型", supp=tmp_path / "fewer")
    for name, other in (("supp", "lead"), ("lead", "why"), ("why", "base"), ("base", "supp")):
        stops("停止", **{name: folders / other})
    last = tmp_path / "last"  # 2.3-19 最後一步的那一份，不能當成挑出來的
    shutil.copytree(folders / "base", last)
    plan = json.loads((last / "result.json").read_text(encoding="utf-8"))
    write(last / "result.json", plan | {"last": True})
    stops("不是這一種打分", base=last)
    broken = tmp_path / "broken"
    shutil.copytree(folders / "supp", broken)
    first = list(helper.CLEAN)[0]
    for wrong in (np.zeros(152), np.zeros(153), np.full(153, np.nan)):
        write_times(broken, **{f"{first}|end": wrong})
        stops("窗數或時間不對", supp=broken)
    write_times(broken, extra=np.zeros(1))
    stops("欄位不對", supp=broken)
    (broken / "clean-times.npz").unlink()
    stops("沒有 clean-times.npz", supp=broken)
    path = broken / supp.retest.score_file(supp.all_runs()[TABLES_HELD])
    path.write_bytes(path.read_bytes() + b"x")
    stops("記下的不一樣", supp=broken)
    path.unlink()
    stops("少了", supp=broken)
    plan = json.loads((folders / "supp/result.json").read_text(encoding="utf-8"))
    plan["runs"][supp.all_runs()[TABLES_HELD]]["held_family"] = "accelerator"
    write(broken / "result.json", plan)
    stops("藏起來的類別不對", supp=broken)


def test_looking_back_stops_when_the_pack_is_not_the_trained_one(supp, pack, tmp_path):
    hashes = {f: supp.retest.sha(pack["folder"] / f) for f in ("fm_scores.npz", "labels.npz")}
    info = {"pack_attack_families": pack["kept"], supp.TOP_UID: pack["digest"]}
    info["pack_sha256"] = hashes
    infos = {n: info if n.startswith(WEIGHTED) else {} for n in ALL_NEW}
    supp.afterwards(pack["folder"], infos)
    last = f"{WEIGHTED}-M-s4"
    for wrong in ({supp.TOP_UID: "0" * 64}, {"pack_attack_families": {"fuzzing": 68}}):
        with pytest.raises(SystemExit, match="記下的不一樣"):
            supp.afterwards(pack["folder"], infos | {last: info | wrong})
    other = tmp_path / "pack"
    shutil.copytree(pack["folder"], other)
    (other / "labels.npz").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="labels.npz"):
        supp.afterwards(other, infos)
