"""重考打分程式的測試。這裡沒有真的 torch、真的模型、真的資料。

``world`` 用假的 torch 和假的 canfl 模組，讓原本的 ``student_rerun_eval.py`` 和新的程式跑同一批
假模型，再逐一比對存出來的陣列。真的載入權重、在 GPU 上打分，要在主機用 ``--smoke`` 檢查。
"""

import ast
import hashlib
import importlib.util
import itertools
import json
import re
import subprocess
import sys
import types
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

import canfl.student

SCRIPTS = Path(__file__).parents[1] / "scripts"
Windows = namedtuple("Windows", "ids payload")
GROUPS = {  # 抄自 fm_train.GROUPS
    "S1": (False, False, False, False),
    "S1+score": (True, False, False, False),
    "main": (True, True, False, False),
    "C": (False, False, True, False),
}


sys.path.insert(0, str(SCRIPTS))  # 這幾支程式會互相匯入


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = load_script("student_retest_eval")
tt = ev.tables_cli  # student_table_teacher，跟打分程式用的是同一份
NEW, OLD = "student-retest-20261228/runs", "student-fm-guided-20261129"
INPUTS = "student-retest-20261228/inputs"
CALIBRATION = tt.rr.CALIBRATION.relative_to(tt.rr.RUNS)
SHARED = tt.rr.SHARED.relative_to(tt.rr.RUNS)


def pack_of(base, family, tables):
    folder = "student-retest-20261228/packs-two-tables" if tables else f"{OLD}/K"
    return base / folder / (family or "all")


def write_packs(base):
    """假的本地資料、校準檔、老師模型的知識包和兩張表的知識包。內容只是文字，只拿來算 sha256。"""
    for path in (CALIBRATION, *(SHARED / f for f in tt.SHARED_FILES)):
        (base / path).parent.mkdir(parents=True, exist_ok=True)
        (base / path).write_text(path.name)
    for family in (None, "fuzzing"):
        old, new = pack_of(base, family, False), pack_of(base, family, True)
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        files = ("manifest.json", "windows.npz", "labels.npz", "fm_scores.npz")
        for f in (*files, "fm_feat_msg32.npz"):
            (old / f).write_text(f"{f} {family}")
        for f in ("windows.npz", "labels.npz"):
            (new / f).write_bytes((old / f).read_bytes())
        (new / "fm_scores.npz").write_text(f"tables {family}")
        manifest = {"source_pack_sha256": {f: ev.sha(old / f) for f in files}}
        manifest["scores_sha256"] = ev.sha(new / "fm_scores.npz")
        (new / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def write_inputs(base, name):
    """訓練前記下的檔，內容用正式的函式算。"""
    group, _, family, tables = ev.parse_name(name)
    pack = None if group == "S1" else pack_of(base, family, tables)
    path = base / INPUTS / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(tt.describe_inputs(name, pack, base)), encoding="utf-8")


def plan(base, names, locked, smoke=False):
    return ev.plan_runs(base, names, locked, ev.sha(base / CALIBRATION), smoke)


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def write_run(base, run, **change):
    """一個假的訓練結果，設定照名字填。第 20 步和第 30 步同分，規則是取早的。"""
    group, seed, family, tables = ev.parse_name(run)
    path = base / run
    path.mkdir(parents=True)
    pack = None if group == "S1" else str(pack_of(base, family, tables))
    fm = ev.sha(base / "student-retest-20261228/two-tables.npz") if tables else "teacher-sha"
    config = {"group": group, "size": "M", "seed": seed, "held_family": family, "steps": 30}
    config |= {"smoke": False, "commit": "a" * 40, "gpu": "NVIDIA GeForce RTX 4060 Ti"}
    config |= {"feat": "msg32" if group == "main" else None, "pack": pack}
    config |= {"pack_uid_sha256": f"uid-{family}", "pack_fm_sha256": fm}
    config["seeds"] = {"init": seed, "local_mask": seed + 10, "pack_order": seed + 30}
    if run.startswith(NEW):
        write_inputs(base, path.name)
        # 舊程式沒有記錄這些
        config |= {"select_scale": "percentile", **ev.DEFAULTS}
    metrics = {"selected_step": 20}
    metrics["development"] = {
        str(k): {"macro_auc": a} for k, a in ((10, 0.7), (20, 0.9), (30, 0.9))
    }
    drop = change.pop("drop", None)
    for k, v in change.items():
        (metrics if k in metrics else config)[k] = v
    config.pop(drop, None)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    number = int(hashlib.sha256(run.encode()).hexdigest()[:4], 16)
    for step in (10, 20, 30):
        (path / f"step-{step}.pt").write_text(str(number + step))
    return path


def lock_entry(base, run):
    path = base / run
    return {
        "run": run,
        "step": 20,
        "config_sha256": ev.sha(path / "config.json"),
        "metrics_sha256": ev.sha(path / "metrics.json"),
        "checkpoint_sha256": ev.sha(path / "step-20.pt"),
    }


OLD_RUNS = [f"{OLD}/C1b/{g}-M-s0" for g in ("main", "C", "S1", "S1+score")]
OLD_RUNS += [f"{OLD}/C2-loo/fuzzing-S1+score-M-s{s}" for s in (0, 1)]


@pytest.fixture
def base(tmp_path):
    """舊模型和兩張表的檔；``locked`` 是 12/19 鎖定檔的紀錄。"""
    (tmp_path / "student-retest-20261228").mkdir()
    (tmp_path / "student-retest-20261228/two-tables.npz").write_text("tables")
    write_packs(tmp_path)
    for run in OLD_RUNS:
        write_run(tmp_path, run)
    return tmp_path


@pytest.fixture
def locked(base):
    return {run: lock_entry(base, run) for run in OLD_RUNS}


# ---- 要考哪些模型 ----


def test_plan_prints_what_will_run_and_what_is_missing(base, locked, capsys):
    for name in ("main-M-s3", "S1-M-s4", "C-M-s3"):
        write_run(base, f"{NEW}/{name}")
    old = f"{OLD}/C2-loo/fuzzing-S1+score-M-s1"
    names = [f"{NEW}/main-M-s3", f"{NEW}/main-M-s4", f"{NEW}/S1-M-s4", old]
    with pytest.raises(SystemExit, match="完全一樣"):
        plan(base, names, locked)
    text = capsys.readouterr().out
    assert "要考 3 個模型" in text and "不能考" not in text
    assert "main-M-s3：main、種子 3、藏起 None、第 20 步、挑存檔用 percentile、" in text
    assert f"{old}：S1+score、種子 1、藏起 fuzzing、" in text
    assert "舊程式沒有記錄" in text
    assert f"少了 1 個：{NEW}/main-M-s4" in text
    assert f"不在名單上的 1 個：{NEW}/C-M-s3" in text
    assert "0.9" not in text and "0.7" not in text  # 模擬考的成績也不印


def test_plan_accepts_exactly_the_list_and_refuses_extra_folders(base, locked):
    names = [f"{NEW}/main-M-s3", f"{NEW}/fuzzing-tables-S1+score-M-s4", OLD_RUNS[-1]]
    for name in names[:2]:
        write_run(base, name)
    runs = plan(base, names, locked)
    assert list(runs) == names
    assert [r["held_family"] for r in runs.values()] == [None, "fuzzing", "fuzzing"]
    (base / NEW / "something").mkdir()
    for smoke in (False, True):
        with pytest.raises(SystemExit, match="完全一樣"):
            plan(base, names, locked, smoke)


def refused(base, locked, run, capsys):
    with pytest.raises(SystemExit, match="不能考"):
        plan(base, [run], locked)
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("main-M-s3", {"select_scale": "q_align"}, "用的是 q_align"),
        ("main-M-s3", {"drop": "select_scale"}, "用的是 None"),
        (
            "main-M-s3",
            {"held_family": "fuzzing"},
            "held_family：設定檔是 fuzzing，照名字應該是 None",
        ),
        ("main-M-s3", {"smoke": True}, "試跑"),
        ("main-M-s3", {"commit": "unknown"}, "提交編號"),
        ("main-M-s3", {"selected_step": 30}, "規則"),
        ("main-M-s3", {"seed": 4}, "seed：設定檔是 4，照名字應該是 3"),
        ("main-M-s3", {"group": "C"}, "group：設定檔是 C"),
        ("main-M-s3", {"steps": 31}, "steps：這次 31，舊的 30"),
        ("main-M-s3", {"feat": None}, "feat：這次 None，舊的 msg32"),
        ("main-M-s3", {"pack": "/data/other"}, "pack：這次 /data/other"),
        ("main-M-s3", {"drop": "feat"}, "feat：這次沒有記錄"),
        ("main-M-s3", {"dense": True}, "dense：這次 True，預設 False"),
        ("main-M-s3", {"local_fill": False}, "local_fill：這次 False，預設 True"),
        ("main-M-s3", {"surprise": 1}, "surprise：舊的沒有記錄"),
        ("main-M-s3", {"seeds": {"init": 0}}, "不是照種子 3"),
        ("main-M-s3", {"gpu": "NVIDIA GeForce RTX 2080 Ti"}, "gpu："),
        ("tables-S1+score-M-s0", {"pack_uid_sha256": "x"}, "pack_uid_sha256：這次 x"),
        ("tables-S1+score-M-s0", {"pack_fm_sha256": "teacher-sha"}, "two-tables.npz"),
        ("tables-S1+score-M-s0", {"pack": "/data/K/all"}, "不是 packs-two-tables/all"),
        ("fuzzing-tables-S1+score-M-s0", {"held_family": None}, "照名字應該是 fuzzing"),
        ("fuzzing-tables-S1+score-M-s0", {"pack": "/x/packs-two-tables/all"}, "tables/fuzzing"),
    ],
)
def test_plan_stops_on_a_new_model_that_cannot_be_used(base, locked, capsys, name, change, message):
    write_run(base, f"{NEW}/{name}", **change)
    assert message in refused(base, locked, f"{NEW}/{name}", capsys)


@pytest.mark.parametrize("file", ["config.json", "metrics.json", "step-20.pt"])
def test_old_models_must_equal_the_lock(base, locked, capsys, file):
    run = OLD_RUNS[-1]
    path = base / run / file
    path.write_text(path.read_text() + " ")
    key = {"config.json": "config", "metrics.json": "metrics"}.get(file, "checkpoint")
    assert f"{key}_sha256：跟 12/19 鎖定檔不一樣" in refused(base, locked, run, capsys)


def test_old_model_outside_the_lock_and_unknown_names_are_refused(base, locked, capsys):
    run = write_run(base, f"{OLD}/C2-loo/fuzzing-S1+score-M-s4").relative_to(base).as_posix()
    assert "不在 12/19 的鎖定檔" in refused(base, locked, run, capsys)
    (base / NEW / "main-M-shuffled-s0").mkdir(parents=True)
    assert "名字認不得" in refused(base, locked, f"{NEW}/main-M-shuffled-s0", capsys)


def test_the_reference_config_must_equal_the_lock(base, locked, capsys):
    write_run(base, f"{NEW}/main-M-s3")
    locked[f"{OLD}/C1b/main-M-s0"]["config_sha256"] = "changed"
    assert "設定檔跟 12/19 鎖定檔不一樣" in refused(base, locked, f"{NEW}/main-M-s3", capsys)


@pytest.mark.parametrize("name", ["config.json", "metrics.json", "step-20.pt"])
def test_plan_stops_on_unfinished_training(base, locked, capsys, name):
    (write_run(base, f"{NEW}/main-M-s3") / name).unlink()
    assert name in refused(base, locked, f"{NEW}/main-M-s3", capsys)


def test_smoke_plan_takes_the_first_model_that_exists(base, locked):
    names = [f"{NEW}/main-M-s3", *OLD_RUNS[-2:]]
    assert list(plan(base, names, locked, smoke=True)) == [OLD_RUNS[-2]]


def test_expected_list(tmp_path):
    path = tmp_path / "e.txt"
    path.write_text("# 補練\nmain-s3\n\n C-s3 \n", encoding="utf-8")
    assert ev.read_expected(path) == ["main-s3", "C-s3"]
    for bad in ("", "# x\n", "a\na\n"):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(SystemExit):
            ev.read_expected(path)


def test_every_registered_model_name_is_understood():
    names = ev.read_expected(SCRIPTS.parent / "docs/steps/2.3-18-exam-models.txt")
    assert all(ev.parse_name(n) for n in names)
    assert ev.parse_name(f"{NEW}/reverse_light_on-tables-S1+score-M-s4") == (
        *("S1+score", 4, "reverse_light_on"),
        True,
    )
    assert ev.reference_of("S1+score", "fuzzing") == f"{OLD}/C2-loo/fuzzing-S1+score-M-s0"
    assert ev.reference_of("S1", None) == f"{OLD}/C1b/S1-M-s0"


def test_known_config_fields_are_those_of_fm_train():
    """設定檔的欄位和預設值直接跟 fm_train 的原始碼核對（那個模組會匯入 torch）。"""
    path = SCRIPTS.parent / "src/canfl/student/fm_train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    config = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "config"
    )
    keys = {k.value for k in config.keys}
    assert set(ev.DEFAULTS) | {"select_scale"} <= keys
    # 其餘都是 12/01 以前的程式就有的欄位
    assert keys - set(ev.DEFAULTS) - {"select_scale"} == {
        *("group", "size", "feat", "schedule", "seed", "smoke", "commit", "gpu", "parameters"),
        *("pack", "pack_uid_sha256", "pack_fm_sha256", "held_family", "exclude_dev_recordings"),
        *("local_uid_sha256", "steps", "score_from_step", "checkpoints", "loss_weights"),
        *("optimizer", "seeds", "calibration_seed"),
    }
    seeds = next(v for k, v in zip(config.keys, config.values, strict=True) if k.value == "seeds")
    assert ast.unparse(seeds) == (
        "{'init': args.seed, 'local_mask': args.seed + 10, 'pack_order': args.seed + 30}"
    )


# ---- 寫檔、不覆蓋、接著跑 ----


def test_resume_skips_finished_models_and_never_overwrites(tmp_path):
    out = tmp_path / "out"
    plan = {"smoke": False, "runs": {"a": {"seed": 0}, "b": {"seed": 1}}}
    windows = {"test_uid": np.arange(3)}
    calls = []

    def score(name, info):
        calls.append(name)
        if name == "b" and calls.count("b") == 1:
            raise RuntimeError("中斷")
        return {"test|fill": np.full(3, info["seed"])}

    with pytest.raises(RuntimeError):
        ev.score_all(out, plan, windows, score)
    assert not (out / "result.json").exists()
    before = (out / "scores/a.npz").read_bytes()
    with pytest.raises(SystemExit, match="另一次考試"):
        ev.score_all(out, plan | {"smoke": True}, windows, score)
    with pytest.raises(SystemExit, match="窗跟這次不一樣"):
        ev.score_all(out, plan, {"test_uid": np.arange(4)}, score)
    ev.score_all(out, plan, windows, score)
    assert calls == ["a", "b", "b"]
    assert (out / "scores/a.npz").read_bytes() == before
    assert sorted(p.name for p in out.iterdir()) == [
        "plan.json",
        "result.json",
        "scores",
        "scores.json",
        "windows.npz",
    ]
    assert ev.read_json(out / "scores.json") == {n: ev.sha(out / f"scores/{n}.npz") for n in "ab"}
    with pytest.raises(SystemExit, match="已經考完"):
        ev.score_all(out, plan, windows, score)
    with pytest.raises(SystemExit, match="不覆蓋"):
        ev.save_new(out, "scores/a.npz", windows)


def half_done(out, stop_at="b"):
    """考到 ``stop_at`` 那個模型時中斷。回傳（計畫, 窗, 打分函式, 打過分的模型）。"""
    plan = {"smoke": False, "runs": {n: {"seed": i} for i, n in enumerate("abc")}}
    windows, calls = {"test_uid": np.arange(3)}, []

    def score(name, info):
        calls.append(name)
        if name == stop_at and calls.count(name) == 1:
            raise RuntimeError("中斷")
        return {"test|fill": np.full(3, info["seed"])}

    with pytest.raises(RuntimeError):
        ev.score_all(out, plan, windows, score)
    return plan, windows, score, calls


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("changed", "a：分數檔跟記錄的不一樣"),
        ("no record", "a：有分數檔，但沒有記錄"),
        ("deleted", "a：有記錄，但分數檔不見了"),
        ("stranger", "scores/z.npz：不是這次考試的檔"),
        ("unknown record", "z：記錄裡有它"),
    ],
)
def test_resume_stops_when_saved_scores_do_not_match(tmp_path, problem, message):
    out = tmp_path / "out"
    args = half_done(out)
    records = ev.read_json(out / "scores.json")
    assert set(records) == {"a"}
    if problem == "changed":
        np.savez(out / "scores/a.npz", **{"test|fill": np.zeros(3) + 7})
    elif problem == "no record":
        (out / "scores.json").unlink()
    elif problem == "deleted":
        (out / "scores/a.npz").unlink()
    elif problem == "stranger":
        np.savez(out / "scores/z.npz", x=np.zeros(1))
    else:
        ev.write_json(out / "scores.json", records | {"z": "0"})
    with pytest.raises(SystemExit, match=message):
        ev.score_all(out, *args[:3])
    assert args[3] == ["a", "b"] and not (out / "result.json").exists()


def test_interrupted_between_the_record_and_the_rename(tmp_path, monkeypatch):
    """記錄寫好、分數檔還沒改名就中斷：接著考要把改名做完，不重新打分。"""
    out = tmp_path / "out"
    replace = ev.os.replace

    def broken(source, target):
        if Path(target).name == "a.npz":
            raise RuntimeError("中斷")
        replace(source, target)

    monkeypatch.setattr(ev.os, "replace", broken)
    plan, windows, score, calls = half_done(out, stop_at=None)
    monkeypatch.setattr(ev.os, "replace", replace)
    assert not (out / "scores/a.npz").exists() and calls == ["a"]
    ev.score_all(out, plan, windows, score)
    assert calls == ["a", "b", "c"]
    records = ev.read_json(out / "scores.json")
    assert records == {n: ev.sha(out / f"scores/{n}.npz") for n in "abc"}


# ---- 訓練前記下的輸入檔 ----


def test_new_models_need_the_inputs_written_before_training(base, locked, capsys):
    name = "main-M-s3"
    write_run(base, f"{NEW}/{name}")
    info = plan(base, [f"{NEW}/{name}"], locked)[f"{NEW}/{name}"]
    path = base / INPUTS / f"{name}.json"
    assert info["inputs_sha256"] == ev.sha(path)
    record = ev.read_json(path)
    path.write_text(json.dumps(record | {"pack": "/elsewhere"}), encoding="utf-8")
    assert "訓練前記的是 /elsewhere" in refused(base, locked, f"{NEW}/{name}", capsys)
    path.write_text(json.dumps(record | {"files": {}}), encoding="utf-8")
    assert "輸入檔 calibration 跟訓練前不一樣" in refused(base, locked, f"{NEW}/{name}", capsys)
    path.unlink()
    assert "沒有訓練前記下的" in refused(base, locked, f"{NEW}/{name}", capsys)


@pytest.mark.parametrize(
    ("name", "file", "message"),
    [
        ("S1-M-s3", CALIBRATION, "校準檔跟 12/19"),
        ("S1-M-s3", SHARED / "manifest.json", "輸入檔 shared/manifest.json"),
        ("S1-M-s3", SHARED / "local.npz", "輸入檔 shared/local.npz"),
        ("S1-M-s3", SHARED / "dev.npz", "輸入檔 shared/dev.npz"),
        ("main-M-s3", f"{OLD}/K/all/fm_feat_msg32.npz", "輸入檔 pack/fm_feat_msg32.npz"),
        ("main-M-s3", f"{OLD}/K/all/fm_scores.npz", "fm_scores.npz differ"),
        ("C-M-s3", f"{OLD}/K/all/labels.npz", "labels.npz differ"),
        (
            "tables-S1+score-M-s0",
            "student-retest-20261228/packs-two-tables/all/fm_scores.npz",
            "fm_scores.npz differ",
        ),
    ],
)
def test_stops_when_an_input_changed_after_training(base, locked, capsys, name, file, message):
    write_run(base, f"{NEW}/{name}")
    before = ev.sha(base / CALIBRATION)
    plan(base, [f"{NEW}/{name}"], locked)
    (base / file).write_text("changed")
    with pytest.raises(SystemExit, match="不能考"):
        ev.plan_runs(base, [f"{NEW}/{name}"], locked, before)
    assert message in capsys.readouterr().out


def test_shared_files_are_read_only_once(base, locked, monkeypatch):
    names = [f"{NEW}/{n}" for n in ("main-M-s3", "main-M-s4", "S1+score-M-s3", "S1-M-s3")]
    for name in names:
        write_run(base, name)
    read, original = [], ev.sha
    monkeypatch.setattr(ev, "sha", lambda path: read.append(Path(path)) or original(path))
    plan(base, names, locked)
    for file in (SHARED / "local.npz", f"{OLD}/K/all/fm_scores.npz", f"{OLD}/K/all/windows.npz"):
        assert read.count(base / file) == 1


# ---- 跟原本的程式比 ----


class World:
    names = (
        f"{NEW}/main-M-s3",
        f"{NEW}/C-M-s4",
        f"{NEW}/S1-M-s3",
        f"{NEW}/tables-S1+score-M-s0",
        f"{NEW}/fuzzing-tables-S1+score-M-s0",
        f"{OLD}/C2-loo/fuzzing-S1+score-M-s1",
    )

    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path
        self.encoded, self.skipped = [], []
        rng = np.random.default_rng(0)
        table = np.zeros(400, [("seg", "i4"), ("label", "i1")])
        table["seg"] = rng.integers(0, 4, 400)
        table["label"] = rng.integers(0, 13, 400)
        world = self

        def payload_of(can_id):
            return np.repeat(can_id[..., None], 8, axis=-1).astype(np.uint8)

        class Context:
            hash = "table"
            dev, test = np.arange(0, 90), np.arange(200, 330)
            segments = [types.SimpleNamespace(dyno=d) for d in (True, False, None, True)]
            recordings = np.array([f"rec{i % 7}" for i in range(400)])

            def raw(self, ids):
                world.encoded.append(np.asarray(ids))
                ids = np.asarray(ids)
                can_id = ids[:, None] % 5 + np.arange(128) % 3
                return {"window_uid": ids, "can_id": can_id, "data": payload_of(can_id)}

        Context.table = table

        def win(ids):
            return Windows(np.asarray(ids), np.asarray(ids) * 3 % 11)

        class Model:
            def __init__(self, n, **settings):
                self.settings = (n, *settings.values())

            def load_state_dict(self, state):
                self.state = state

            def to(self, device):
                return self

        def score_windows(model, x, device, head, fill=True):
            base = np.sin(x.ids * 0.37 + model.state) + 0.01 * x.payload
            out = {"fill": base.astype(np.float32)} if fill else {}
            return out | ({"head": (base * 2 + 1).astype(np.float32)} if head else {})

        def halves(n):
            order = np.random.default_rng(2312).permutation(n)
            return np.sort(order[: n // 2]), np.sort(order[n // 2 :])

        def load_windows(path, vocab, extra=()):
            with np.load(path) as z:
                return win(z["window_uid"]), {k: z[k] for k in ("window_uid", *extra)}

        def masquerade_recordings(context):
            return {"r2": {"seg": 0, "part": "val"}}

        def whole_recordings(context, vocab, skip_part=None):
            world.skipped.append(skip_part)
            recs = {"r1": ("test", 1000, 9), "r2": ("val", 2000, 5), "r3": ("test", 3000, 7)}
            row = {"t": [0], "starts": [0], "a": 0, "b": 1, "kind": "masq"}
            return {
                n: {"part": p, "win": win(np.arange(a, a + k)), **row}
                for n, (p, a, k) in recs.items()
                if p != skip_part
            }

        torch = types.ModuleType("torch")
        torch.device = lambda name: name
        torch.load = lambda path, weights_only: float(Path(path).read_text())
        torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)
        data = types.ModuleType("canfl.student.data")
        data.RoadWindows = types.SimpleNamespace(load=Context)
        data.uid_digest, data.TEACHER_SHA256 = digest, "teacher"
        data.encode = lambda raw, vocab: win(raw["window_uid"])
        fm = types.ModuleType("canfl.student.fm_train")
        fm.SIZES, fm.GROUPS, fm.FMStudent = {"M": (128, 4)}, GROUPS, Model
        fm.load_windows, fm.calibration_halves, fm.score_windows = (
            load_windows,
            halves,
            score_windows,
        )
        fm.fuse = lambda ca, x, how, scale: next(iter(x.values()))
        model = types.ModuleType("canfl.student.model")
        model.Windows = Windows
        sft = types.ModuleType("student_fm_test")
        sft.__file__ = str(tmp_path / "helper.py")
        sft.sha, sft.STUDY = ev.sha, tmp_path / "study"
        for key in ("CAL", "VOCAB_MANIFEST", "TEACHER_REF", "TEACHER_REF_JSON", "META"):
            setattr(sft, key, tmp_path / key)
        sft.CAL = tmp_path / "cal.npz"
        sft.TEACHER_REF = tmp_path / "teacher.npz"
        sft.whole_recordings = whole_recordings
        sft.masquerade_recordings = masquerade_recordings
        sft.family_result = lambda *a: None
        sft.class_metrics = lambda *a: {"macro10": 0.5, "per_class": {}}
        sft.per_message = lambda *a: None
        sft.moriano_aucs = lambda *a: np.array([0.5])
        for name, module in (("data", data), ("fm_train", fm), ("model", model)):
            monkeypatch.setitem(sys.modules, f"canfl.student.{name}", module)
            monkeypatch.setattr(canfl.student, name, module, raising=False)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "student_fm_test", sft)
        self.rr = load_script("student_rerun_eval")  # 原本的程式，一個字都沒改
        monkeypatch.setitem(sys.modules, "student_rerun_eval", self.rr)

        (tmp_path / "helper.py").write_text("x")
        (tmp_path / "META").write_text("{}")
        (tmp_path / "VOCAB_MANIFEST").write_text('{"id_vocab": [1, 2, 3]}')
        (tmp_path / "TEACHER_REF_JSON").write_text('{"q99": 1.0}')
        uid = np.arange(500, 561)
        groups = np.array([f"g{i % 5}" for i in range(61)])
        can_id = uid[:, None] % 4 + np.arange(128) % 3
        cal = {"can_id": can_id, "data": payload_of(can_id), "recording_group": groups}
        np.savez(sft.CAL, window_uid=uid, label=np.zeros(61, int), **cal)
        (tmp_path / CALIBRATION).write_bytes(sft.CAL.read_bytes())
        # 訓練用的開發集：訓練前記下的檔會記它的 sha256，所以先寫
        dev = {"window_uid": Context.dev, "label": Context.dev % 3}
        dev["recording_group"] = Context.dev.astype(str)
        np.savez(tmp_path / SHARED / "dev.npz", **dev)
        (tmp_path / SHARED / "manifest.json").write_text('{"id_vocab": [1, 2, 3]}')
        for name in self.names[:-1]:
            write_run(tmp_path, name)
        monkeypatch.setattr(tt, "exam_models", lambda: list(self.names))
        frames = Frames(can_id=can_id[0], data=payload_of(can_id[0]))
        Context.segments[0].frames = frames
        ref = {"window_uid": Context.test, "score_top5": np.zeros(130)}
        np.savez(sft.TEACHER_REF, teacher_sha256=np.array("teacher"), **ref)
        self.lock = {"partial": False, "runs": [lock_entry(tmp_path, r) for r in OLD_RUNS]}
        self.lock |= {
            "script_sha256": ev.sha(self.rr.__file__),
            "helper_sha256": ev.sha(sft.__file__),
        }
        self.lock |= {"calibration_sha256": ev.sha(sft.CAL), "metadata_sha256": ev.sha(sft.META)}
        self.lock["vocab_manifest_sha256"] = ev.sha(sft.VOCAB_MANIFEST)
        self.lock["teacher_reference_sha256"] = ev.sha(sft.TEACHER_REF)
        self.lock["teacher_reference_json_sha256"] = ev.sha(sft.TEACHER_REF_JSON)
        self.lock |= {"window_table_hash": "table", "test_uid_sha256": digest(Context.test)}
        self.lock["dev_uid_sha256"] = digest(Context.dev)
        self.context = Context

    def original(self, smoke):
        path = self.root / "original-lock.json"
        runs = []
        for name in self.names:
            config = json.loads((self.root / name / "config.json").read_text(encoding="utf-8"))
            who = {k: config[k] for k in ("group", "size", "seed", "held_family", "gpu")}
            runs.append(who | lock_entry(self.root, name))
        path.write_text(json.dumps(self.lock | {"runs": runs}), encoding="utf-8")
        out = self.root / "original"
        self.rr.run(types.SimpleNamespace(lock=path, out=out, smoke=smoke, limit=0))
        return out

    def new(self, *extra, calibration=None, names=None):
        path = self.root / "lock.json"
        path.write_text(json.dumps(self.lock), encoding="utf-8")
        (self.root / "expect.txt").write_text("\n".join(names or self.names), encoding="utf-8")
        out = self.root / "retest"
        argv = ["--base", self.root, "--calibration", calibration or self.root / "cal.npz"]
        argv += ["--expect", self.root / "expect.txt", "--old-lock", path, "--out", out, *extra]
        ev.main([str(a) for a in argv])
        return out


class Frames(types.SimpleNamespace):
    def __len__(self):
        return len(self.can_id)


@pytest.fixture
def world(base, monkeypatch):
    return World(base, monkeypatch)


def assert_same_npz(a, b, allow_extra=None):
    """b 要跟 a 完全一樣（欄位、順序、型別、內容）；``allow_extra`` 開頭的欄位可以只在 b。"""
    with np.load(a) as x, np.load(b) as y:
        extra = [k for k in y.files if k not in x.files]
        assert all(allow_extra and k.startswith(allow_extra) for k in extra)
        assert x.files == [k for k in y.files if k not in extra]
        for key in x.files:
            assert x[key].dtype == y[key].dtype, key
            np.testing.assert_array_equal(x[key], y[key], err_msg=key)
        return y.files


@pytest.mark.parametrize("smoke", [False, True])
def test_saved_arrays_are_identical_to_the_original_script(world, smoke, capsys):
    old = world.original(smoke)
    capsys.readouterr()
    new = world.new(*["--smoke"] * smoke)
    text = capsys.readouterr().out
    assert_same_npz(old / "windows.npz", new / "windows.npz")
    names = [n.replace("/", "__") for n in (world.names[:1] if smoke else world.names)]
    assert sorted(p.stem for p in (new / "scores").iterdir()) == sorted(names)
    for name in names:
        held = "rec|" if "fuzzing" in name else None  # 原本的程式不替藏起一類的模型存整段錄製
        file = f"scores/{name}.npz"
        keys = assert_same_npz(old / file, new / file, allow_extra=held)
        parts = ["cal_a", "cal_b", "dev", "test", "rec|r2"] + ["rec|r1", "rec|r3"] * (not smoke)
        comps = ["fill"] if "__S1-M" in name else ["fill", "head"]
        assert set(keys) == {f"{p}|{c}" for p in parts for c in comps}
    for word in ("auc", "AUROC", "test10", "dev10", "0.5", "偵測", "誤報"):
        assert word not in text


def test_smoke_never_encodes_a_test_window(world):
    world.new("--smoke")
    assert world.skipped == ["test"]
    assert not np.isin(np.concatenate(world.encoded), world.context.test).any()


def test_result_json_is_what_student_gates_checks(world):
    gates_cli = load_script("student_gates")
    out = world.new()
    where = {n.replace("/", "__"): out for n in world.names}
    groups = {
        "main": {"runs": {3: f"{NEW}/main-M-s3".replace("/", "__")}},
        "C": {"runs": {4: f"{NEW}/C-M-s4".replace("/", "__")}},
        "S1": {"runs": {3: f"{NEW}/S1-M-s3".replace("/", "__")}},
        "tables-S1+score": {"runs": {0: f"{NEW}/tables-S1+score-M-s0".replace("/", "__")}},
    }
    gates_cli.check_eval_result(where, groups)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["smoke"] is False
    assert set(result["runs"][f"{NEW}/main-M-s3"]) == {
        *("group", "size", "seed", "held_family", "gpu", "select_scale", "pack", "pack_fm_sha256"),
        *("step", "train_commit", "config_sha256", "metrics_sha256", "checkpoint_sha256"),
        "inputs_sha256",
    }
    with pytest.raises(SystemExit, match="已經考完"):
        world.new()


@pytest.mark.parametrize("smoke", [False, True])
def test_two_tables_save_the_same_windows_npz(world, smoke, monkeypatch):
    """兩張表的考試和學生模型的考試用同一份假資料，``windows.npz`` 要完全一樣。"""
    from canfl.student import tables

    extra = ["--smoke"] * smoke
    students = world.new(*extra)
    script = load_script("student_table_teacher")
    monkeypatch.setattr(script, "OLD_LOCK", world.root / "lock.json")
    run = types.ModuleType("canfl.teacher.run")
    run.commit = lambda: "a" * 40
    monkeypatch.setitem(sys.modules, "canfl.teacher.run", run)
    monkeypatch.setattr(importlib.import_module("canfl.teacher"), "run", run, raising=False)
    calibration = world.root / "cal.npz"
    with np.load(calibration) as z:
        uid, ids, payload = z["window_uid"], z["can_id"], z["data"]
    manifest = {"window_table_hash": "table", "calibration_uid_sha256": digest(uid)}
    manifest |= {k: world.lock[k] for k in ("dev_uid_sha256", "test_uid_sha256")}
    (world.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    counted = tables.count([(ids[:9], payload[:9])])
    meta = {"window_table_hash": "table", "calibration_sha256": ev.sha(calibration)}
    table = world.root / "table.npz"
    tables.save(table, counted, tables.calibrate(counted, ids, payload), meta)
    out = world.root / "exam-two-tables"
    argv = ["x", "score", "--table", table, "--calibration", calibration, "--out", out, *extra]
    monkeypatch.setattr("sys.argv", [str(a) for a in argv])
    script.main()
    assert_same_npz(students / "windows.npz", out / "windows.npz")
    gates_cli = load_script("student_gates")
    gates_cli.check_same_windows([students, out])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["smoke"] is smoke and list(result["runs"]) == ["two-tables"]


def test_smoke_output_is_refused_by_student_gates(world):
    gates_cli = load_script("student_gates")
    out = world.new("--smoke")
    with pytest.raises(gates_cli.GateError, match="smoke"):
        gates_cli.check_eval_result({"main-s3": out}, {})


@pytest.mark.parametrize("key", ["window_table_hash", "test_uid_sha256", "dev_uid_sha256"])
def test_stops_when_windows_differ_from_the_old_exam(world, key):
    world.lock[key] = "changed"
    with pytest.raises(SystemExit, match="不一樣"):
        world.new()
    assert not (world.root / "retest").exists()


@pytest.mark.parametrize("key", ["script_sha256", "helper_sha256", "metadata_sha256"])
def test_stops_when_the_scoring_code_or_metadata_changed(world, key):
    world.lock[key] = "changed"
    with pytest.raises(SystemExit, match="changed after locking"):
        world.new()


def test_stops_on_another_calibration_file(world):
    other = world.root / "other.npz"
    np.savez(other, window_uid=np.arange(61))
    with pytest.raises(SystemExit, match="校準檔"):
        world.new(calibration=other)


def test_output_cannot_be_inside_the_runs_folder(world):
    with pytest.raises(SystemExit, match="不能放在"):
        world.new("--out", world.root / NEW / "out")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda n: n[:-1], "名單少了 1 個"),
        (lambda n: [*n, "student-fm-guided-20261129/C1b/main-M-s0"], "名單多了 1 個"),
        (lambda n: [n[1], n[0], *n[2:]], "順序不一樣，從第 1 個開始"),
    ],
)
def test_the_formal_exam_needs_the_registered_list(world, capsys, change, message):
    names = change(list(world.names))
    with pytest.raises(SystemExit, match="跟登記的不一樣"):
        world.new(names=names)
    assert message in capsys.readouterr().out
    assert not (world.root / "retest").exists()


def test_smoke_does_not_check_the_list(world):
    world.new("--smoke", names=world.names[:1] + world.names[1:][::-1])


def test_the_registered_file_is_the_registered_list():
    names = ev.read_expected(SCRIPTS.parent / "docs/steps/2.3-18-exam-models.txt")
    assert len(names) == 103
    ev.check_registered(names)


def test_a_partial_lock_is_for_smoke_only(world):
    world.lock["partial"] = True
    with pytest.raises(SystemExit, match="試跑的鎖定檔"):
        world.new()
    assert not (world.root / "retest").exists()
    world.new("--smoke")


def test_importing_the_script_does_not_import_torch():
    code = (
        "import sys; sys.modules['torch'] = None; sys.path[:0] = sys.argv[1:]; "
        "import student_retest_eval as e; assert len(e.tables_cli.exam_models()) == 103"
    )
    paths = [str(SCRIPTS), str(SCRIPTS.parent / "src")]
    subprocess.run([sys.executable, "-c", code, *paths], check=True)


# ---- 2.3-22：同一支程式，名單和核對換成 student_exam 的 ----


@pytest.fixture
def revised(world, monkeypatch):
    """假的 2.3-22 名單：挑中的 2 個、沿用的 1 個、最後一步的 2 個。"""
    exam = importlib.import_module("student_exam")
    chosen = {n: exam.old_style(n) for n in (f"{NEW}/C-M-s4", f"{NEW}/tables-S1+score-M-s0")}
    reused = {n: exam.old_style(n) for n in (f"{OLD}/C1b/C-M-s0",)}
    last = {f"{n}@last": (chosen | reused)[n] for n in (f"{OLD}/C1b/C-M-s0", f"{NEW}/C-M-s4")}
    for name, models in (("selected", chosen), ("reused", reused), ("last", last)):
        monkeypatch.setattr(exam, f"{name}_models", lambda models=models: models)
    monkeypatch.setattr(exam, "LAST_STEP", dict.fromkeys(exam.LAST_STEP, 30))
    monkeypatch.setattr(exam, "strangers", lambda base: [])
    world.exam, world.revised_names = exam, [*chosen, *last]
    # 訓練紀錄補上核對會看的類別成績和損失（照 fm_train 的格式）
    names = list(exam.G.CLASSES10.values())
    for run in (*chosen, *reused):
        path = world.root / run / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        for row in metrics["development"].values():
            row["per_class"] = dict.fromkeys(names, row["macro_auc"])
        path.write_text(json.dumps(metrics | {"loss": [{"step": 30, "x": 1.0}]}), encoding="utf-8")
    rows = []
    for run in OLD_RUNS:
        config = json.loads((world.root / run / "config.json").read_text(encoding="utf-8"))
        who = {k: config[k] for k in ("group", "size", "seed", "held_family", "gpu")}
        rows.append(who | {"train_commit": config["commit"]} | lock_entry(world.root, run))
    world.lock["runs"] = rows
    (world.root / "lock.json").write_text(json.dumps(world.lock), encoding="utf-8")
    # 12/19 的正式打分：用原本的程式跑，輸出放在鎖定檔旁邊
    fuse = lambda ca, x, how, scale: exam.G.fuse(ca, x, scale)  # noqa: E731
    monkeypatch.setattr(sys.modules["canfl.student.fm_train"], "fuse", fuse)
    out = world.root / "result"
    world.rr.run(
        types.SimpleNamespace(lock=world.root / "lock.json", out=out, smoke=False, limit=0)
    )
    world.encoded.clear()  # 之後只看新的打分程式讀了哪些窗
    world.skipped.clear()
    # 開發集的窗，和訓練時替每個存檔存的開發集分數
    fm = sys.modules["canfl.student.fm_train"]
    monkeypatch.setattr(fm, "held_labels", lambda family: (), raising=False)
    shared = world.root / SHARED
    with np.load(shared / "dev.npz") as z:
        label = z["label"]
    for run, step in itertools.product((*chosen, *reused), (20, 30)):
        model = fm.FMStudent(3)
        model.load_state_dict(float((world.root / run / f"step-{step}.pt").read_text()))
        scores = fm.score_windows(model, fm.load_windows(shared / "dev.npz", 3)[0], "cpu", True)
        path = world.root / run / f"dev-step-{step}.npz"
        np.savez(path, labels=label, fused=scores["fill"], **scores)
    # 模擬考的打分紀錄：挑中的、最後一步的；挑中的那一份也有分數檔
    for folder, step in (("mock", 20), ("mock-last", 30)):
        runs = {n: {} for n in exam.mock.all_runs().values()}
        for run in {m.run for m in last.values()}:
            files = ("config.json", "metrics.json", f"step-{step}.pt")
            keys = ("config_sha256", "metrics_sha256", "checkpoint_sha256")
            runs[run] = {k: ev.sha(world.root / run / f) for k, f in zip(keys, files, strict=True)}
            seed = int(run[-1])
            runs[run] |= {"step": step, "seed": seed, "held_family": None}
        doc = json.dumps({"smoke": False, "last": step == 30, "runs": runs})
        path = world.root / exam.mock.NEW_ROOT / folder
        path.mkdir(parents=True)
        for f in ("plan.json", "result.json"):
            (path / f).write_text(doc, encoding="utf-8")
    monkeypatch.setattr(exam.mock, "CLEAN", {"r2": 5})
    run = f"{OLD}/C1b/C-M-s0"
    path = world.root / exam.mock.NEW_ROOT / "mock" / ev.score_file(run)
    path.parent.mkdir()
    with np.load(world.root / "result" / ev.score_file(run)) as z:
        np.savez(path, **{k: z[k] for k in z.files if not k.startswith("test")})
    (path.parents[1] / "scores.json").write_text(json.dumps({run: ev.sha(path)}), encoding="utf-8")
    exam_command(world, "verify-weights", "weights.json", "--device", "cpu")
    world.encoded.clear()
    exam_command(world, "lock", "model-lock.json")
    return world


def exam_command(world, op, out, *extra):
    argv = [op, "--base", world.root, "--old-lock", world.root / "lock.json", *extra]
    argv += ["--weights", world.root / "weights.json"] if op == "lock" else []
    world.exam.main([str(a) for a in [*argv, "--out", world.root / out]])
    return json.loads((world.root / out).read_text(encoding="utf-8"))


def revised_exam(world, out, *extra, lock="model-lock.json"):
    more = ["--rules", "2.3-22", "--out", world.root / out, *extra]
    more += ["--model-lock", world.root / lock] if lock else []
    world.new(*more, names=world.revised_names)
    return world.root / out


def test_selected_and_last_checkpoints_are_scored_apart(revised, capsys):
    root = revised.root
    a, b = revised_exam(revised, "exam"), revised_exam(revised, "exam-last", "--last")
    text = capsys.readouterr().out
    assert "0.9" not in text and "0.7" not in text and "AUROC" not in text
    docs = [json.loads((d / "result.json").read_text(encoding="utf-8")) for d in (a, b)]
    assert [d["checkpoint"] for d in docs] == ["selected", "last"]
    assert docs[0]["model_lock_sha256"] == docs[1]["model_lock_sha256"]
    assert docs[0]["model_lock_sha256"] == ev.sha(root / "model-lock.json")
    name = f"{NEW}/C-M-s4"
    assert (docs[0]["runs"][name]["step"], docs[1]["runs"][f"{name}@last"]["step"]) == (20, 30)
    file = name.replace("/", "__")
    assert (a / f"scores/{file}.npz").is_file() and not (b / f"scores/{file}.npz").exists()
    with np.load(a / f"scores/{file}.npz") as x, np.load(b / f"scores/{file}@last.npz") as y:
        assert x.files == y.files and not np.array_equal(x["test|head"], y["test|head"])
    assert_same_npz(a / "windows.npz", b / "windows.npz")
    # 挑中存檔的分數，跟原本那支打分程式存的一樣
    old = revised.original(False)
    assert_same_npz(old / f"scores/{file}.npz", a / f"scores/{file}.npz")


def test_the_two_checkpoints_cannot_share_a_folder(revised):
    revised_exam(revised, "exam")
    with pytest.raises(SystemExit, match="已經考完了"):
        revised_exam(revised, "exam", "--last")


def test_the_revised_exam_needs_the_lock_and_the_list(revised):
    with pytest.raises(SystemExit, match="要給 --model-lock"):
        revised_exam(revised, "exam", lock=None)
    names = revised.revised_names
    revised.revised_names = names[:-1]
    with pytest.raises(SystemExit, match="名單跟 2.3-22 登記的"):
        revised_exam(revised, "exam")
    revised.revised_names = names
    path = revised.root / "model-lock.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    lock["selected"][names[0]]["step"] = 10
    path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(SystemExit, match="跟鎖定檔不一樣"):
        revised_exam(revised, "exam")
    assert not (revised.root / "exam").exists()


def test_a_model_that_changed_after_the_lock_is_refused(revised):
    path = revised.root / NEW / "C-M-s4" / "step-30.pt"
    original = path.read_bytes()
    path.write_text("7")  # 只動最後一步的存檔
    with pytest.raises(SystemExit, match="不能考"):  # 模擬考記過這個存檔
        revised_exam(revised, "exam")
    run = f"{NEW}/tables-S1+score-M-s0"
    (revised.root / NEW / "C-M-s4" / "step-30.pt").write_bytes(original)
    (revised.root / run / "step-20.pt").write_text("7")  # 沒有更早的紀錄，權重核對的結果知道
    with pytest.raises(SystemExit, match=f"要重跑 verify-weights：.*{re.escape(run)}"):
        revised_exam(revised, "exam")


def test_old_scores_and_programs_that_changed_after_the_lock_are_refused(revised, monkeypatch):
    path = revised.root / "result" / ev.score_file(f"{OLD}/C1b/C-M-s0")
    before = path.read_bytes()
    with np.load(path) as z:
        np.savez(path, **{k: z[k] + (k.startswith("test")) for k in z.files})
    with pytest.raises(SystemExit, match=r"跟鎖定檔不一樣：\['reused_scores'\]"):
        revised_exam(revised, "exam")
    path.write_bytes(before)
    changed = revised.exam.programs() | {revised.exam.SCORER: "x"}
    monkeypatch.setattr(revised.exam, "programs", lambda: changed)
    with pytest.raises(SystemExit, match="鎖定以後程式換過：.*student_retest_eval"):
        revised_exam(revised, "exam")
    assert not (revised.root / "exam").exists()


def test_the_records_equal_the_lock_that_the_verdict_reads(revised):
    """打分寫的紀錄，判定那一邊拿鎖定檔逐欄比，要剛好通過。"""
    exam, root = revised.exam, revised.root
    lock = json.loads((root / "model-lock.json").read_text(encoding="utf-8"))
    for kind, extra in (("selected", []), ("last", ["--last"])):
        out = revised_exam(revised, f"exam-{kind}", *extra)
        doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
        sha = ev.sha(root / "model-lock.json")
        exam.check_against_lock(out, doc, kind, lock, sha)
        with pytest.raises(exam.GateError, match="model_lock_sha256"):
            exam.check_against_lock(out, doc, kind, lock, "x")
    assert exam.read_model_lock(root / "model-lock.json") == lock


def test_the_revised_smoke_run_never_encodes_a_test_window(revised):
    out = revised_exam(revised, "smoke", "--smoke", lock=None)
    assert not np.isin(np.concatenate(revised.encoded), revised.context.test).any()
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["smoke"] is True


# ---- 鎖定以前核對權重（verify-weights），和鎖定時要用它的結果 ----

TABLES0 = f"{NEW}/tables-S1+score-M-s0"  # 沒有更早的權重紀錄


def test_the_lock_keeps_the_weight_check_and_names_what_has_no_record(revised, capsys):
    lock = exam_command(revised, "lock", "again.json")
    names = [*revised.exam.weight_targets()]
    assert list(lock["weights"]["models"]) == names and len(names) == 5
    row = lock["weights"]["models"][TABLES0]
    assert (
        row["step"] == 20
        and row["checkpoint_sha256"] == lock["selected"][TABLES0]["checkpoint_sha256"]
    )
    assert set(row["largest_gap"]) == {"fill", "head"} and max(row["largest_gap"].values()) == 0
    assert lock["no_earlier_record"] == {"weights": [TABLES0], "mock_exam_scores": []}
    text = capsys.readouterr().out
    assert f"權重沒有更早的紀錄可比的有 1 個：{TABLES0}" in text
    assert "模擬考的分數沒有更早的紀錄可比的有 0 個：沒有" in text


def test_the_weight_check_reads_the_development_windows_only(revised):
    """只讀 dev.npz，不從總表切窗；窗不是登記的開發集就停。"""
    revised.encoded.clear()
    exam_command(revised, "verify-weights", "w2.json", "--device", "cpu")
    assert revised.encoded == []
    path = revised.root / SHARED / "dev.npz"
    uid = revised.context.test[:90]
    np.savez(path, window_uid=uid, label=np.zeros(90, int), recording_group=uid.astype(str))
    with pytest.raises(SystemExit, match="不是 12/19 鎖定檔記的開發集"):
        exam_command(revised, "verify-weights", "w3.json", "--device", "cpu")


@pytest.mark.parametrize("bad", ["", "PK 壞掉的 zip", "5"])
def test_a_bad_weight_file_never_reaches_the_lock(revised, bad):
    """空檔、壞檔、別人的權重：verify-weights 停；拿舊的核對結果來鎖定，lock 也停。"""
    (revised.root / TABLES0 / "step-20.pt").write_text(bad, encoding="utf-8")
    with pytest.raises(SystemExit, match=f"1 個權重檔有問題：{re.escape(TABLES0)}"):
        exam_command(revised, "verify-weights", "w2.json", "--device", "cpu")
    assert not (revised.root / "w2.json").exists()
    with pytest.raises(SystemExit, match="要重跑 verify-weights"):
        exam_command(revised, "lock", "again.json")
    assert not (revised.root / "again.json").exists()


def without_a_model(doc):
    doc["models"].pop(TABLES0)


def too_far(doc):
    doc["models"][TABLES0]["largest_gap"]["head"] = 0.5


def not_checked(doc):
    row = doc["models"][TABLES0]
    doc["models"][TABLES0] = {"run": row["run"], "step": 20, "note": "x"}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d["programs"].update({"scripts/student_exam.py": "x"}), "programs"),
        (lambda d: d.update(tolerance=1), "tolerance"),
        (lambda d: d.update(dev_sha256="x"), "dev_sha256"),
        (lambda d: d["models"][TABLES0].update(dev_step_sha256="x"), "tables-S1"),
        (without_a_model, "模型跟名單不一樣"),
        (too_far, "tables-S1"),
        (not_checked, "tables-S1"),
    ],
)
def test_the_lock_needs_a_weight_check_of_the_same_files(revised, change, match):
    path = revised.root / "weights.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match=match):
        exam_command(revised, "lock", "again.json")
    path.unlink()
    with pytest.raises(SystemExit, match="先跑 verify-weights"):
        exam_command(revised, "lock", "again.json")


@pytest.mark.parametrize("file", ["score", "scores.json"])
def test_a_missing_mock_exam_score_file_stops_the_lock(revised, file):
    """模擬考打過分的，檔案不見了要停，不能寫成「沒有更早的紀錄可比」。"""
    folder = revised.root / revised.exam.mock.NEW_ROOT / "mock"
    (folder / (ev.score_file(f"{OLD}/C1b/C-M-s0") if file == "score" else file)).unlink()
    with pytest.raises(SystemExit, match="打過分，但找不到分數檔"):
        exam_command(revised, "lock", "again.json")


@pytest.mark.parametrize("extra", [["--last"], ["--model-lock", "x"]])
def test_the_new_options_need_the_new_rules(world, extra):
    with pytest.raises(SystemExit, match="要跟 --rules 2.3-22 一起用"):
        world.new(*extra)
