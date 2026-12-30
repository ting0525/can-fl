"""2.3-22 打分以前的核對（設定、步數、知識包、訓練前記下的檔、存檔），和逐訊息模型的打分算法。

假的主機資料夾，內容都是造的；只有最後一個測試用真的（很小的）模型在 CPU 上打分。
"""

import ast
import importlib
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
exam = importlib.import_module("student_exam")
retest, mock, final, cli = exam.retest, exam.mock, exam.final, exam.tables_cli
RUNS = exam.rr_jobs.RUNS
FINAL, DENSE = "student-final-20261231/runs", "student-dense-20261229/runs"
MAIN, MAIN_DENSE = f"{DENSE}/S1+dense-M-s0", f"{DENSE}/main-dense-M-s3"
B1, B2_TABLES = f"{FINAL}/T-S1+dense-M-s1", f"{FINAL}/T-S1+dense-held-fuzzing-M-s1"
B2_TEACHER = f"{FINAL}/S1+dense-held-fuzzing-M-s1"
OLD_HELD = "student-rerun-20261219/loo/s-fuzzing-dense-s0"
STRICT = (MAIN, MAIN_DENSE, B1, B2_TABLES, B2_TEACHER)
MODELS = exam.selected_models()
CAL = exam.rr_jobs.CALIBRATION.relative_to(RUNS)
SHARED = exam.rr_jobs.SHARED.relative_to(RUNS)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text, encoding="utf-8")


# ---- 假的訓練結果：照 fm_train 實際寫的格式另外寫一份，不從受測的程式拿 ----

CHECKPOINTS = [10557, 10685, 10813, 10941, 11069, 11197, 11325, 11453, 11581]
CHECKPOINTS += [11709, 11837, 11965, 12093, 12221, 12349, 12477, 12605]
INJECTED = ("correlated_signal", "max_speedometer", "reverse_light_off", "reverse_light_on")
TEN = [*INJECTED, "fuzzing", "accelerator", *(f"masq_{n}" for n in INJECTED)]
TRAIN = "dd8a2e8043cb77f65909c1293695587a4ed209ce"  # 2.3-22 的 65 次訓練
OTHER = "f61b79a1a03e00af4d1b984435d6673189d00b07"


def training_config(group, seed, family, pack, uid, fm):
    """``config.json`` 的每一個欄位，順序也照 ``fm_train.train``。"""
    return {
        "group": group,
        "size": "M",
        "feat": "msg32" if group == "main-dense" else None,
        "schedule": "T",
        "seed": seed,
        "smoke": False,
        "commit": OTHER,
        "gpu": "NVIDIA GeForce RTX 4060 Ti",
        "parameters": 612345,
        "pack": pack,
        "pack_uid_sha256": uid,
        "pack_fm_sha256": fm,
        "held_family": family,
        "shuffle_targets_seed": None,
        "local_fill": True,
        "pack_fill": False,
        "dense": True,
        "select_scale": "percentile",
        "exclude_dev_recordings": None,
        "local_uid_sha256": "local",
        "steps": 12605,
        "score_from_step": 10558,
        "checkpoints": CHECKPOINTS,
        "loss_weights": {"beta": 1.0, "gamma": 1.0},
        "optimizer": {"name": "AdamW", "lr": 0.001, "weight_decay": 0.01, "clip": 1.0},
        "seeds": {"init": seed, "local_mask": seed + 10, "pack_order": seed + 30},
        "calibration_seed": 2312,
        "local_windows": 112613,
        "local_batches_per_pass": 3519,
    }


def dev_row(auc, family=None):
    """一個存檔在模擬考上的成績；藏起來的那一類和它的偽裝版不列。"""
    kept = [n for n in TEN if family is None or n.removeprefix("masq_") != family]
    one = {"macro_auc": auc, "per_class": dict.fromkeys(kept, auc)}
    one |= {"dyno_macro_auc": auc, "road_vs_dyno_normal_auc": 0.5}
    return one | {"components": {c: dict(one) for c in ("fill", "head")}}


def training_metrics(group, family, best=11709):
    terms = {"local_mlm": 1.0} | ({"fm_feat": 1.0} if group == "main-dense" else {})
    logs = [{"step": s, **terms} for s in range(100, 10557, 100)]
    logs += [{"step": s, **terms, "fm_score_msg": 1.0} for s in (10600, 12600, 12605)]
    row = dev_row(0.75, family)
    return {
        "seconds": 480.0,
        "parameters": 612345,
        "selected_step": best,
        "development": {str(k): dev_row(0.75 if k == best else 0.5, family) for k in CHECKPOINTS},
        "selected": {"max": row, "mean": row},
        "held_family_development": {},
        "selected_components": row["components"],
        "cpu_ms_per_window": 1.0,
        "loss": logs,
    }


def write_step(path, step, inside=None):
    """``torch.save`` 的外形：zip，每個檔的路徑開頭是存檔當時的檔名。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo(f"step-{inside or step}/data.pkl"), f"{path.parent} {step}")


def write_model(base, run, best=11709, **change):
    """一個設定全對的訓練結果；``change`` 改掉一部分（「拿掉」表示沒有那個欄位）。"""
    m = MODELS[run]
    pack = exam.pack_of(m, base)
    made = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    source = (str(pack), made["window_uid_sha256"], made["fm_sha256"])
    config = training_config(m.trained_as, m.seed, m.family, *source)
    if run.startswith(FINAL):
        config["commit"] = TRAIN
    if m.check == "old-dense":
        config["gpu"] = "NVIDIA GeForce RTX 2080 Ti"
    metrics = training_metrics(m.trained_as, m.family, best)
    for k, v in change.items():
        target = metrics if k in metrics else config
        target[k] = v
        if v == "拿掉":
            del target[k]
    write(base / run / "config.json", config)
    write(base / run / "metrics.json", metrics)
    for step in {10557, 11709, 12605, best}:
        write_step(base / run / f"step-{step}.pt", step)


def write_record(base, run):
    owner, root = (final, final.ROOT) if run.startswith(FINAL) else (mock, mock.NEW_ROOT)
    name = run.rsplit("/", 1)[1]
    write(base / root / "inputs" / f"{name}.json", owner.describe_inputs(name, base))


@pytest.fixture
def base(tmp_path):
    """校準窗、本地窗、兩張表、老師模型的知識包、兩種兩張表的知識包（每窗一個、每條訊息各一個）。"""
    write(tmp_path / CAL, "calibration")
    write(tmp_path / SHARED / "manifest.json", {"local_uid_sha256": "local"})
    for f in ("local.npz", "dev.npz"):
        write(tmp_path / SHARED / f, f)
    table = tmp_path / cli.TABLE.relative_to(RUNS)
    write(table, "two tables")
    done = {}
    for family in (None, *exam.rr_jobs.FAMILIES):
        name = family or "all"
        teacher = tmp_path / cli.SOURCE_PACKS.relative_to(RUNS) / name
        about = {"held_family": family, "window_uid_sha256": f"uid {name}"}
        write(teacher / "manifest.json", about | {"fm_sha256": "teacher"})
        for f in ("windows.npz", "labels.npz", "fm_scores.npz", "fm_msg_nll.npz"):
            write(teacher / f, f"{f} {name}")
        write(teacher / "fm_feat_msg32.npz", "features")
        source = {p.name: retest.sha(p) for p in teacher.iterdir() if "feat" not in p.name}
        msg = final.pack_path(final.TABLES, family, tmp_path)
        write(msg / "fm_msg_nll.npz", f"tables {name}")
        about |= {"fm_sha256": retest.sha(table), "source_pack_sha256": source}
        about |= {"scores_sha256": retest.sha(msg / "fm_msg_nll.npz"), "source_pack": str(teacher)}
        write(msg / "windows.npz", f"windows.npz {name}")
        write(msg / "manifest.json", about | {"formula": final.FORMULA})
        old = tmp_path / cli.PACKS.relative_to(RUNS) / name  # 2.3-18 的，每窗一個
        write(old / "manifest.json", about)
        done[name] = {
            "held_family": family,
            "source_pack": str(teacher),
            "manifest_sha256": retest.sha(msg / "manifest.json"),
            "windows_sha256": source["windows.npz"],
            "scores_sha256": about["scores_sha256"],
            "teacher_scores_sha256": source["fm_msg_nll.npz"],
            "teacher_manifest_sha256": source["manifest.json"],
        }
    # 訓練用的那一版 student_final.py（dd8a2e8）做完 7 份才寫的檔；副本裡的舊版不讀它
    shared = {f: retest.sha(tmp_path / SHARED / f) for f in cli.SHARED_FILES}
    made = {"packs": done, "shared_sha256": shared}
    made["calibration_sha256"] = retest.sha(tmp_path / CAL)
    write(final.pack_path(final.TABLES, None, tmp_path).parent / "complete.json", made)
    for run in STRICT:
        write_model(tmp_path, run)
        write_record(tmp_path, run)
    write_model(tmp_path, OLD_HELD)
    return tmp_path


def locked(base, run=OLD_HELD):
    files = {"config": "config.json", "metrics": "metrics.json", "checkpoint": "step-11709.pt"}
    row = {f"{k}_sha256": retest.sha(base / run / f) for k, f in files.items()}
    return {run: row | {"step": 11709, "train_commit": OTHER}}


def check(base, run, lock=None, **kw):
    calibration = retest.sha(base / CAL)
    return exam.describe(base, MODELS[run], lock or {}, calibration, **kw)


@pytest.mark.parametrize("run", STRICT)
def test_a_correct_model_is_accepted(base, run):
    info, bad = check(base, run)
    m = MODELS[run]
    assert bad == []
    assert (info["group"], info["exam_group"], info["score_source"]) == (
        m.trained_as,
        m.group,
        m.source,
    )
    assert info["step"] == info["selected_step"] == 11709 and info["checkpoint"] == "selected"
    assert info["checkpoint_sha256"] == retest.sha(base / run / "step-11709.pt")
    assert info["step_in_file"] == 11709
    said = (
        "等於2.3-22 登記的提交"
        if run.startswith(FINAL)
        else "只檢查格式：提交編號沒有更早的紀錄可比"
    )
    assert info["commit_check"] == said
    assert "macro_auc" not in json.dumps(info)  # 不帶任何成績
    exam.check_info(run, m, info, "selected")


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"group": "S1+score"}, "group"),
        ({"seed": 3}, "seed"),
        ({"steps": 12604}, "steps"),
        ({"score_from_step": 1}, "score_from_step"),
        ({"dense": False}, "dense"),
        ({"dense": "拿掉"}, "dense：沒有記錄"),
        ({"feat": "msg32"}, "feat"),
        ({"held_family": "fuzzing"}, "held_family"),
        ({"shuffle_targets_seed": 2313}, "shuffle_targets_seed"),
        ({"select_scale": "q_align"}, "select_scale"),
        ({"smoke": True}, "smoke"),
        ({"pack_subset": "unseen"}, "pack_subset"),
        ({"exclude_dev_recordings": ["x"]}, "exclude_dev_recordings"),
        ({"commit": "abc1234"}, "提交編號"),
        ({"commit": OTHER.upper()}, "提交編號"),
        ({"commit": "0" * 40}, "提交編號不對"),
        ({"gpu": "NVIDIA GeForce RTX 2080 Ti"}, "顯示卡"),
        ({"pack": "/other/K/all"}, "pack："),
        ({"pack_uid_sha256": "x"}, "pack_uid_sha256"),
        ({"pack_fm_sha256": "x"}, "pack_fm_sha256"),
        ({"local_uid_sha256": "x"}, "local_uid_sha256"),
        ({"loss": [{"step": 12605, "local_mlm": 1.0, "fm_score": 1.0}]}, "loss"),
        ({"selected_step": 10557}, "存檔不符合"),
        ({"seeds": {"init": 0}}, "seeds"),
    ],
)
def test_a_wrong_setting_is_refused(base, change, word):
    write_model(base, MAIN, **change)
    info, bad = check(base, MAIN)
    assert bad and any(word in x for x in bad), bad


def test_per_window_tables_cannot_pass_as_per_message_tables(base):
    """兩種知識包記的表是同一個 sha256，只能靠路徑、做法和訓練前記下的檔分出來。"""
    old = base / cli.PACKS.relative_to(RUNS) / "all"
    made = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    assert made["fm_sha256"] == retest.sha(base / cli.TABLE.relative_to(RUNS))
    write_model(base, B1, pack=str(old))
    assert any("pack：" in x for x in check(base, B1)[1])
    # 就算路徑對，知識包的內容換成每窗一個的做法也不行
    write_model(base, B1)
    pack = final.pack_path(final.TABLES, None, base) / "manifest.json"
    write(pack, {k: v for k, v in json.loads(pack.read_text("utf-8")).items() if k != "formula"})
    bad = check(base, B1)[1]
    assert any("formula" in x for x in bad) and any("訓練前記下的檔" in x for x in bad)


@pytest.mark.parametrize("run", STRICT)
@pytest.mark.parametrize("where", ["calibration", "shared", "pack", "record", "no record"])
def test_changed_inputs_are_refused(base, run, where):
    root = final.ROOT if run.startswith(FINAL) else mock.NEW_ROOT
    record = base / root / "inputs" / f"{run.rsplit('/', 1)[1]}.json"
    calibration = retest.sha(base / CAL)
    if where == "calibration":
        write(base / CAL, "changed")
    elif where == "shared":
        write(base / SHARED / "dev.npz", "changed")
    elif where == "pack":
        write(exam.pack_of(MODELS[run], base) / "fm_msg_nll.npz", "changed")
    elif where == "record":
        write(record, json.loads(record.read_text("utf-8")) | {"name": "x"})
    else:
        record.unlink()
    assert exam.describe(base, MODELS[run], {}, calibration)[1]


def test_old_dense_models_must_equal_the_lock(base):
    info, bad = check(base, OLD_HELD, locked(base))
    assert bad == [] and (info["exam_group"], info["held_family"]) == ("main-dense", "fuzzing")
    assert "不在 12/19 的鎖定檔" in check(base, OLD_HELD)[1][-1]
    lock = locked(base)
    write_step(base / OLD_HELD / "step-11709.pt", 1, inside=11709)
    assert "checkpoint_sha256" in check(base, OLD_HELD, lock)[1][0]


def test_the_last_checkpoint_is_another_file_with_another_name(base):
    m = MODELS[MAIN]
    name = f"{MAIN}@last"
    assert exam.last_models()[name] == m
    info, bad = check(base, MAIN, last=True)
    assert bad == [] and (info["step"], info["selected_step"]) == (12605, 11709)
    assert info["checkpoint"] == "last"
    assert info["checkpoint_sha256"] == retest.sha(base / MAIN / "step-12605.pt")
    exam.check_info(name, m, info, "last")
    for kind, wrong in (("selected", info), ("last", check(base, MAIN)[0])):
        with pytest.raises(exam.GateError, match="checkpoint"):
            exam.check_info(name, m, wrong, kind)
    assert retest.score_file(name) != retest.score_file(MAIN)
    (base / MAIN / "step-12605.pt").unlink()
    assert check(base, MAIN, last=True)[1] == ["最後一步的存檔不見了"]


def test_check_models_prints_who_but_no_results(base, capsys):
    models = {n: MODELS[n] for n in (MAIN, B2_TABLES)}
    calibration = retest.sha(base / CAL)
    write_model(base, MAIN, best=10557)
    runs = exam.check_models(base, models, {}, calibration, retest.sha)
    text = capsys.readouterr().out
    assert list(runs) == [MAIN, B2_TABLES] and exam.before_scores(runs[MAIN])
    assert "第 10557 步（那時還沒開始教分數）" in text and "0.75" not in text
    assert f"{B2_TABLES}：T-S1+dense、種子 1、藏起 fuzzing、第 11709 步；權重比過：沒有更早" in text
    models[f"{FINAL}/T-S1+dense-M-s2"] = MODELS[f"{FINAL}/T-S1+dense-M-s2"]  # 還沒練
    with pytest.raises(SystemExit, match="全部練完才一起考"):
        exam.check_models(base, models, {}, calibration, retest.sha)


def test_unknown_folders_next_to_the_new_models_are_reported(base):
    assert exam.strangers(base) == []
    (base / DENSE / "S1+dense-shuffled-M-s0").mkdir()  # 已知的對照，不考
    (base / FINAL / "S1+dense-M-s9").mkdir()
    assert exam.strangers(base) == [f"{FINAL}/S1+dense-M-s9"]


def test_expected_settings_follow_the_training_program():
    from canfl.student import data, fm_train

    for group in ("S1+dense", "main-dense"):
        last, start, steps = fm_train.schedule(group, "T")
        m = next(m for m in MODELS.values() if m.group == group and m.check == "strict")
        want = exam.expected(m)
        assert (want["steps"], want["score_from_step"], want["checkpoints"]) == (last, start, steps)
        assert group in fm_train.DENSE and group not in (*fm_train.NO_LOCAL, *fm_train.PACK_FILL)
        assert want["local_windows"] // data.BATCH == want["local_batches_per_pass"]
    for group, last in exam.LAST_STEP.items():
        assert fm_train.schedule(group, "T")[0] == last
    # 分數可以相同的教法：有分數頭、不教特徵；分數頭的形式照訓練程式
    for m in MODELS.values():
        score, feature, label, _ = fm_train.GROUPS[m.trained_as]
        head = m.trained_as in (*fm_train.DENSE, *fm_train.POOLED)
        want = head if (score or label) and not feature else None
        assert exam.UNTAUGHT_HEAD.get(m.trained_as) is want
    # 寫死的設定，跟訓練程式寫進 config.json 的一樣
    tree = ast.parse(Path(fm_train.__file__).read_text(encoding="utf-8"))
    config = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "config"
    )
    found = {k.value: ast.unparse(v) for k, v in zip(config.keys, config.values, strict=True)}
    for key in ("loss_weights", "optimizer"):
        assert ast.literal_eval(found[key]) == exam.FIXED[key]
    assert set(exam.expected(MODELS[MAIN])) <= set(found)


# ---- 假的訓練結果跟真的格式一樣 ----


def test_the_fake_training_files_have_the_real_format(tmp_path):
    """真的跑一次 ``fm_train.train``（CPU、4 步），欄位要跟上面自己寫的假檔一樣。"""
    training = importlib.import_module("test_student_fm")
    from canfl.student import fm_train

    study = training.study.__wrapped__ if hasattr(training.study, "__wrapped__") else None
    if study is None:
        pytest.skip("這個版本的 pytest 拿不到 fixture 的函式")
    folder = types.SimpleNamespace(mktemp=lambda name: tmp_path)
    made = study(folder)
    out = tmp_path / "out"
    fm_train.train(training.options(made, "S1+dense", out))
    real = {n: json.loads((out / f"{n}.json").read_text("utf-8")) for n in ("config", "metrics")}
    fake = {"config": training_config("S1+dense", 0, None, "p", "u", "f")}
    fake["metrics"] = training_metrics("S1+dense", None)
    assert list(real["config"]) == list(fake["config"])
    assert list(real["metrics"]) == list(fake["metrics"])
    rows = [next(iter(x["metrics"]["development"].values())) for x in (real, fake)]
    assert set(rows[0]) <= set(rows[1]) and set(rows[0]["components"]) == set(rows[1]["components"])
    assert {"macro_auc", "per_class", "components"} <= set(rows[0])
    logs = [x["metrics"]["loss"][-1] for x in (real, fake)]
    assert set(logs[0]) == set(logs[1])
    # 真的存檔，裡面寫的就是存檔時的步數；換檔名也看得出來
    assert exam.check_stored_step(out / "step-4.pt", 4) == (4, [])
    shutil.copy(out / "step-4.pt", tmp_path / "step-2.pt")
    assert "裡面寫的是第 4 步" in exam.check_stored_step(tmp_path / "step-2.pt", 2)[1][0]


# ---- 藏起來的類別、訓練紀錄 ----


def test_the_ten_classes_of_the_mock_exam():
    assert sorted(TEN) == sorted(exam.G.CLASSES10.values())


@pytest.mark.parametrize("run", [B2_TEACHER, B2_TABLES, OLD_HELD])
@pytest.mark.parametrize(
    "names",
    [
        ["fuzzing"],  # Codex 的反例：設定寫藏起 fuzzing，成績卻只有 fuzzing
        TEN,  # 根本沒有藏
        [n for n in TEN if n not in ("fuzzing", "accelerator")],  # 少了不該少的
    ],
)
def test_the_held_family_must_be_absent_from_the_selection(base, run, names):
    dev = training_metrics("S1+dense", "fuzzing")["development"]
    dev["11709"] = dev["11709"] | {"per_class": dict.fromkeys(names, 0.75)}
    write_model(base, run, development=dev)
    lock = locked(base) if run == OLD_HELD else {}
    assert any("類別多了" in x for x in check(base, run, lock)[1])


def test_the_masked_version_of_the_held_family_counts_too(base):
    """藏起 ``max_speedometer`` 的，``masq_max_speedometer`` 也不能出現。"""
    run = f"{FINAL}/S1+dense-held-max_speedometer-M-s1"
    write_model(base, run)
    write_record(base, run)
    assert check(base, run)[1] == []
    dev = training_metrics("S1+dense", "max_speedometer")["development"]
    for row in dev.values():
        row["per_class"] = row["per_class"] | {"masq_max_speedometer": row["macro_auc"]}
    write_model(base, run, development=dev)
    assert any("多了 ['masq_max_speedometer']" in x for x in check(base, run)[1])


def broken(**change):
    dev = training_metrics("S1+dense", None)["development"]
    dev["12605"] = dev["12605"] | change
    return dev


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"development": broken(per_class=dict.fromkeys(TEN[1:], 0.5))}, "少了 ['correlated"),
        ({"development": broken(macro_auc=float("nan"))}, "AUROC 不在 0～1"),
        ({"development": broken(per_class=dict.fromkeys(TEN, float("nan")))}, "AUROC 不在 0～1"),
        ({"development": broken(per_class=dict.fromkeys(TEN, -0.1))}, "AUROC 不在 0～1"),
        ({"development": broken(per_class=dict.fromkeys(TEN, 0.6))}, "平均不是這幾類的平均"),
        ({"loss": [{"step": 12600, "local_mlm": 1.0, "fm_score_msg": 1.0}]}, "最後一筆是第 12600"),
        (
            {"loss": [{"step": 12605, "local_mlm": float("nan"), "fm_score_msg": 1.0}]},
            "NaN 或無限大",
        ),
    ],
)
def test_broken_training_records_are_refused(base, change, word):
    write_model(base, MAIN, **change)
    bad = check(base, MAIN)[1]
    assert any(word in x for x in bad), bad


def test_the_65_new_models_need_the_registered_commit(base):
    write_model(base, B2_TEACHER, commit=OTHER)
    assert any("2.3-22 登記的提交是 dd8a2e8" in x for x in check(base, B2_TEACHER)[1])
    lock = locked(base)
    lock[OLD_HELD]["train_commit"] = TRAIN  # 12/19 的，跟那次鎖定檔記的比
    assert any("12/19 鎖定檔是 dd8a2e8" in x for x in check(base, OLD_HELD, lock)[1])


# ---- 權重有沒有被換過 ----


def swap_steps(base, run, a=11709, b=12605):
    """Codex 的反例：兩個存檔的內容對調，檔名不動。"""
    one, two = (base / run / f"step-{s}.pt" for s in (a, b))
    x, y = one.read_bytes(), two.read_bytes()
    one.write_bytes(y)
    two.write_bytes(x)


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("run", [MAIN, B2_TEACHER])
def test_exchanged_checkpoints_are_found_from_the_file_itself(base, run, last):
    swap_steps(base, run)
    assert any("檔案可能被換過" in x for x in check(base, run, last=last)[1])


@pytest.fixture
def exams(base):
    """模擬考的兩個打分資料夾（挑中的、最後一步的），格式照 ``student_mock_exam.score``。"""
    for folder, last in (("mock", False), ("mock-last", True)):
        runs = {}
        for (group, seed, family), run in mock.all_runs().items():
            runs[run] = {"group": group, "seed": seed, "held_family": family, "step": 1}
            runs[run] |= {f"{k}_sha256": "x" for k in ("config", "metrics", "checkpoint")}
        for run in (MAIN, MAIN_DENSE):
            step = 12605 if last else 11709
            files = {"config": "config.json", "metrics": "metrics.json"}
            files["checkpoint"] = f"step-{step}.pt"
            hashes = {f"{k}_sha256": retest.sha(base / run / f) for k, f in files.items()}
            runs[run] |= {"step": step, **hashes}
        doc = {"smoke": False, "unseen": False, "last": last, "runs": runs}
        for f in ("plan.json", "result.json"):
            write(base / mock.NEW_ROOT / folder / f, doc)
    write(base / mock.NEW_ROOT / "report/result.json", {"chosen": "main-dense", "last": None})
    return base


def stops_with(base, capsys, names, word):
    models = {n: exam.last_models().get(n) or MODELS[n] for n in names}
    calibration = retest.sha(base / CAL)
    with pytest.raises(SystemExit, match="不能考"):
        exam.check_models(base, models, {}, calibration, retest.sha, exams=exam.mock_exams(base))
    assert word in capsys.readouterr().out


def test_weights_are_compared_with_the_mock_exam(exams, capsys):
    names = (MAIN, f"{MAIN}@last", MAIN_DENSE, B2_TEACHER)
    models = {n: exam.last_models().get(n) or MODELS[n] for n in names}
    found = exam.mock_exams(exams)
    assert [(k, d.name) for k, d, _ in found] == [("selected", "mock"), ("last", "mock-last")]
    who = (exams, models, {}, retest.sha(exams / CAL), retest.sha)
    runs = exam.check_models(*who, exams=found)
    said = [runs[n]["earlier_records"] for n in names]
    assert said == [
        ["模擬考的打分紀錄（mock）"],
        ["模擬考的打分紀錄（mock-last）"],
        ["模擬考的打分紀錄（mock）"],
        ["沒有更早的紀錄可比"],
    ]


@pytest.mark.parametrize("name", [MAIN, f"{MAIN}@last", MAIN_DENSE])
def test_other_weights_than_in_the_mock_exam_are_refused(exams, capsys, name):
    """存檔裡寫的步數也對，只有權重不同：靠模擬考記下的 sha256。"""
    run = name.removesuffix("@last")
    step = 12605 if name.endswith("@last") else 11709
    write_step(exams / run / f"step-{step}.pt", 1, inside=step)
    stops_with(exams, capsys, [name], "checkpoint_sha256 跟模擬考")


def test_another_selected_step_than_in_the_mock_exam_is_refused(exams, capsys):
    write_model(exams, MAIN, best=11837)
    stops_with(exams, capsys, [MAIN], "step 跟模擬考（mock）記的不一樣")


@pytest.mark.parametrize("folder", ["mock", "mock-last"])
def test_the_lock_needs_both_mock_exam_records(exams, folder):
    path = exams / mock.NEW_ROOT / folder / "result.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    write(path, doc | {"seconds": 1})
    with pytest.raises(SystemExit, match="plan.json 和 result.json 不一樣"):
        exam.mock_exams(exams)
    write(path, doc | {"smoke": True})
    with pytest.raises(SystemExit, match="找不到模擬考的打分紀錄"):
        exam.mock_exams(exams)


# ---- 沿用的 12/19 分數檔 ----

C0, D0 = (mock.run_path(g, 0) for g in ("C", "main-dense"))


def old_scores(rng):
    parts = {"cal_a": 60, "cal_b": 60, "dev": 40, "test": 50}
    parts |= {f"rec|{n}": 10 for n in (*mock.CLEAN, *exam.G.CLEAN_COUNTS)}
    return {
        f"{p}|{c}": rng.normal(size=n).astype(np.float32)
        for p, n in parts.items()
        for c in ("fill", "head")
    }


@pytest.fixture
def old(tmp_path):
    """12/19 的打分資料夾（兩個模型），和模擬考替同樣兩個存檔打的分數。"""
    rng, folder, mocks = np.random.default_rng(3), tmp_path / "result", tmp_path / "mock"
    runs, rows, saved = {}, {}, {}
    for run in (C0, D0):
        z = old_scores(rng)
        info = {"group": run, "size": "M", "seed": 0, "held_family": None, "step": 11709}
        q99 = {}
        for scale in ("q_align", "percentile"):
            a, b = ({c: z[f"{p}|{c}"] for c in ("fill", "head")} for p in ("cal_a", "cal_b"))
            q99[scale] = {"q99": float(np.quantile(exam.G.fuse(a, b, scale), 0.99))}
        runs[run], rows[run] = info, info | q99
        same = {k: v + np.float32(1e-5) for k, v in z.items() if k.split("|")[0] != "test"}
        for place, arrays in ((folder, z), (mocks, same)):
            path = place / retest.score_file(run)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **arrays)
        saved[run] = retest.sha(mocks / retest.score_file(run))
    write(folder / "result.json", {"smoke": False, "lock_sha256": "lock", "runs": rows})
    write(mocks / "scores.json", saved)
    found = [("selected", mocks, {"runs": rows})]
    return types.SimpleNamespace(folder=folder, runs=runs, exams=found, rows=rows)


def exchange(old, keys):
    """兩個模型的分數檔，``keys`` 開頭的部分對調。"""
    files = [old.folder / retest.score_file(n) for n in (C0, D0)]
    a, b = (exam.load_arrays(f) for f in files)
    for f, mine, other in ((files[0], a, b), (files[1], b, a)):
        np.savez(f, **{k: other[k] if k.startswith(keys) else v for k, v in mine.items()})


UNPROTECTED = "12/19 的考卷分數沒有更早的雜湊可比，從這次鎖定起才受保護"


def test_reused_scores_are_hashed_and_checked(old, capsys):
    out = exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)
    assert {n: x["sha256"] for n, x in out.items()} == {
        n: retest.sha(old.folder / retest.score_file(n)) for n in (C0, D0)
    }
    checks = out[C0]["checks"]
    assert "跟 mock 的分數一樣" in checks["mock_exam"] and checks["exam"] == UNPROTECTED
    # 模擬考沒有分數檔可比，就寫明
    out = exam.check_reused_scores(old.folder, old.runs, "lock", [])
    assert out[C0]["checks"]["mock_exam"] == "沒有更早的紀錄可比"


@pytest.mark.parametrize(
    ("keys", "word"),
    [
        (("cal", "dev", "test", "rec"), "門檻跟 12/19 記的不一樣"),  # 整個檔對調
        (("cal_b",), "門檻跟 12/19 記的不一樣"),
        (("rec",), "rec\\|.* 的分數跟模擬考（mock）差到"),
        (("dev",), "dev 的分數跟模擬考"),
    ],
)
def test_exchanged_old_scores_are_found_when_locking(old, keys, word):
    exchange(old, keys)
    with pytest.raises(SystemExit, match=word):
        exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)


def test_an_exchange_of_exam_windows_only_is_not_claimed_to_be_found(old):
    """只換考卷那一部分，鎖定的時候看不出來：鎖定檔要寫明沒有更早的紀錄可比。"""
    exchange(old, ("test",))
    out = exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)
    assert out[C0]["checks"]["exam"] == UNPROTECTED


def test_the_old_record_must_fit(old):
    with pytest.raises(SystemExit, match="不是照 12/19 那個鎖定檔"):
        exam.check_reused_scores(old.folder, old.runs, "other", old.exams)
    old.runs[C0]["step"] = 12605
    with pytest.raises(SystemExit, match="12/19 紀錄的 step 不一樣"):
        exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)
    (old.folder / retest.score_file(D0)).unlink()
    with pytest.raises(SystemExit, match="沒有 12/19 的打分紀錄或分數檔"):
        exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)


def test_a_missing_mock_exam_score_file_is_a_problem(old):
    old.exams[0][1].joinpath(retest.score_file(D0)).unlink()
    with pytest.raises(SystemExit, match="打過分，但找不到分數檔"):
        exam.check_reused_scores(old.folder, old.runs, "lock", old.exams)


def test_the_old_models_cannot_have_an_all_zero_commit():
    for run in (OLD_HELD, C0, MAIN, B1):
        model = (MODELS | exam.reused_models())[run]
        said, bad = exam.check_commit(model, "0" * 40, {run: {"train_commit": "0" * 40}})
        assert said is None and "提交編號不對" in bad[0]


# ---- 權重檔真的是那個模型的、載得起來：真的（S 大小）模型，CPU ----

RETEST = "student-retest-20261228/runs"
OLD_TABLES0, OLD_TABLES1 = (f"{RETEST}/tables-S1+score-M-s{s}" for s in (0, 1))
ONLY_FILL, HELD_TABLES = f"{RETEST}/S1-M-s3", B2_TABLES
WEIGHTS = (MAIN, f"{MAIN}@last", B1, HELD_TABLES, OLD_TABLES0, OLD_TABLES1, ONLY_FILL, MAIN_DENSE)


@pytest.fixture
def weights(tmp_path, monkeypatch):
    """每個模型的權重、訓練時存的開發集分數和訓練紀錄，都用訓練程式自己的函式寫。"""
    import torch

    from canfl.student import data, fm_train

    training = importlib.import_module("test_student_fm")
    torch.set_num_threads(2)
    rng, shared = np.random.default_rng(4), tmp_path / SHARED
    shared.mkdir(parents=True)
    write(shared / "manifest.json", {"id_vocab": [100, 101, 102]})
    label = np.repeat([0, 1, 5, 6], [6, 2, 2, 2])
    raw = training.raw_windows(rng, len(label), 2000)
    np.savez(shared / "dev.npz", **raw, label=label, recording_group=np.repeat("x", len(label)))
    vocab, cpu = np.array([100, 101, 102]), torch.device("cpu")
    dev, _ = fm_train.load_windows(shared / "dev.npz", vocab, ("label", "recording_group"))
    known = MODELS | exam.last_models() | exam.reused_models()
    targets = {n: known[n] for n in (*WEIGHTS, C0)}
    for i, (name, m) in enumerate(targets.items()):
        torch.manual_seed(i)
        score, feature, true_label, _ = fm_train.GROUPS[m.trained_as]
        config = {"group": m.trained_as, "size": "S", "feat": "msg32" if feature else None}
        config |= {"dense": m.trained_as in fm_train.DENSE, "local_fill": True}
        shape = {"width": 64, "layers": 2, "feat": config["feat"], "dense": config["dense"]}
        model, folder = fm_train.FMStudent(3, **shape), tmp_path / m.run
        folder.mkdir(parents=True, exist_ok=True)
        chosen = 10557 if m.trained_as == "S1" else 11709
        step = exam.LAST_STEP[m.trained_as] if name.endswith("@last") else chosen
        torch.save(model.state_dict(), folder / f"step-{step}.pt")
        scores = fm_train.score_windows(model, dev, cpu, score or true_label)
        np.savez(folder / f"dev-step-{step}.npz", labels=label, fused=scores["fill"], **scores)
        ignore = fm_train.held_labels(m.family)
        row = {c: fm_train.auc_metrics(v, label, None, ignore) for c, v in scores.items()}
        write(folder / "config.json", config)
        path = folder / "metrics.json"
        kept = json.loads(path.read_text("utf-8"))["development"] if path.is_file() else {}
        kept[str(step)] = {"macro_auc": 0.5, "per_class": {}, "components": row}
        write(path, {"selected_step": chosen, "development": kept})
    monkeypatch.setattr(exam, "weight_targets", lambda: targets)
    digest = data.uid_digest(raw["window_uid"])
    return types.SimpleNamespace(
        base=tmp_path,
        run=lambda: exam.verify_weights(tmp_path, digest, "cpu"),
        file=lambda name, kind="step", step=11709: tmp_path / name / f"{kind}-{step}.pt",
        dev=lambda name, step=11709: tmp_path / name / f"dev-step-{step}.npz",
    )


def test_the_right_weights_are_accepted(weights, capsys):
    out = weights.run()
    text = capsys.readouterr().out
    assert list(out["models"]) == [*WEIGHTS, C0] and "不能用" not in text
    for name, row in out["models"].items():
        comps = {"fill"} if name == ONLY_FILL else {"fill", "head"}
        assert set(row["largest_gap"]) == comps
        assert max(row["largest_gap"].values()) < exam.WEIGHT_GAP / 10
        assert f"{name}：最大差 fill " in text  # 每個模型實際差多少都印出來
    assert out["models"][f"{MAIN}@last"]["step"] == 12605
    assert "auc" not in json.dumps(out).lower()  # 不帶成績


def exchange_weights(w, a, b):
    one, two = w.file(a).read_bytes(), w.file(b).read_bytes()
    w.file(a).write_bytes(two)
    w.file(b).write_bytes(one)


def copy_both(w):
    shutil.copy(w.file(OLD_TABLES0), w.file(OLD_TABLES1))
    shutil.copy(w.dev(OLD_TABLES0), w.dev(OLD_TABLES1))


def change_scores(w, name, change):
    z = exam.load_arrays(w.dev(name))
    change(z)
    np.savez(w.dev(name), **z)


def fewer_windows(z):
    z |= {k: v[:-1] for k, v in z.items() if k != "labels"}


def with_nan(z):
    z["head"][0] = np.nan


BROKEN = {
    "空檔": (lambda w: w.file(B1).write_bytes(b""), [B1], "載不起來"),
    "壞掉的 zip": (lambda w: w.file(B1).write_bytes(b"PK\x03\x04" + b"x" * 99), [B1], "載不起來"),
    "寫到一半的 zip": (
        lambda w: w.file(B1).write_bytes(w.file(B1).read_bytes()[:20000]),
        [B1],
        "載不起來",
    ),
    "新練的兩個互換": (lambda w: exchange_weights(w, B1, HELD_TABLES), [B1, HELD_TABLES], "差"),
    "兩張表教的兩個互換": (
        lambda w: exchange_weights(w, OLD_TABLES0, OLD_TABLES1),
        [OLD_TABLES0, OLD_TABLES1],
        "跟訓練時存的差",
    ),
    "複製別人的權重": (lambda w: shutil.copy(w.file(MAIN), w.file(B1)), [B1], "跟訓練時存的差"),
    "權重和開發集分數一起複製": (copy_both, [OLD_TABLES1], "算不出訓練紀錄寫的 AUROC"),
    "別種架構的權重": (lambda w: shutil.copy(w.file(MAIN_DENSE), w.file(B1)), [B1], "載不起來"),
    "沒有 dev-step": (lambda w: w.dev(B1).unlink(), [B1], "沒有 dev-step-11709.npz"),
    "沒有權重檔": (lambda w: w.file(B1).unlink(), [B1], "沒有 step-11709.pt"),
    "形狀不對": (lambda w: change_scores(w, B1, fewer_windows), [B1], "形狀不對"),
    "少了一種分數": (lambda w: change_scores(w, B1, lambda z: z.pop("head")), [B1], "種類不對"),
    "NaN": (lambda w: change_scores(w, B1, with_nan), [B1], "head 跟訓練時存的差 nan"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_wrong_weights_are_found_and_named(weights, capsys, name):
    change, runs, word = BROKEN[name]
    change(weights)
    with pytest.raises(SystemExit) as stopped:
        weights.run()
    assert str(stopped.value) == f"停止：{len(runs)} 個權重檔有問題：{'、'.join(runs)}"
    lines = {x.split("：")[0].strip(): x for x in capsys.readouterr().out.splitlines()}
    assert len(lines) == len(WEIGHTS) + 1  # 一次看完全部，不是碰到第一個就停
    assert all("**不能用**" in lines[run] and word in lines[run] for run in runs)


def test_reused_models_without_development_scores_are_noted(weights, capsys):
    """只沿用分數的 15 個：沒有 dev-step 就寫明，有的話一樣要對。"""
    weights.dev(C0).unlink()
    row = weights.run()["models"][C0]
    assert row["note"] == "沒有 dev-step-11709.npz，沒辦法核對權重"
    assert f"{C0}：最大差 沒有算；沒有 dev-step-11709.npz" in capsys.readouterr().out


def test_reused_weights_are_checked_when_they_can_be(weights):
    shutil.copy(weights.file(OLD_TABLES0), weights.file(C0))
    with pytest.raises(SystemExit, match=f"1 個權重檔有問題：{C0}"):
        weights.run()


def test_the_registered_targets():
    names = list(exam.weight_targets())
    assert len(names) == len(set(names)) == 193 + 20 + 15


# ---- 打分的算法 ----


def calls(function):
    """打分函式裡，載入模型和算分數那兩行（拿掉資料夾的寫法）。"""
    found = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("rr."):
            name = ast.unparse(node.func)
            args = [ast.unparse(a) for a in node.args[1 if name == "rr.load" else 0 :]]
            found[name] = (args, [ast.unparse(k) for k in node.keywords])
    return found


def test_scoring_makes_the_same_calls_as_the_mock_exam():
    def score_one(file):
        tree = ast.parse((SCRIPTS / file).read_text(encoding="utf-8"))
        return next(n for n in ast.walk(tree) if getattr(n, "name", None) == "score_one")

    want = calls(score_one("student_mock_exam.py"))
    assert {"rr.load", "rr.fm_train.score_windows"} <= set(want)
    assert calls(score_one("student_lead.py")) == calls(score_one("student_retest_eval.py")) == want


@pytest.mark.parametrize("group", ["S1+dense", "main-dense"])
def test_the_window_score_of_a_dense_model_is_its_top5_mean(tmp_path, group):
    """真的模型：存檔、照訓練紀錄載回來、打分，一窗的分數是 128 條裡最高 5 條的平均。"""
    import student_rerun_eval as rr
    import torch

    from canfl.student import fm_train
    from canfl.student.model import Windows

    torch.manual_seed(0)
    vocab, n = np.arange(1, 6), 5
    feat = "msg32" if group == "main-dense" else None
    shape = {"width": 128, "layers": 4, "feat": feat, "dense": True}
    models = [fm_train.FMStudent(len(vocab), **shape) for _ in range(2)]
    config = {"group": group, "size": "M", "feat": feat, "dense": True, "local_fill": True}
    write(tmp_path / "m/config.json", config)
    for step, model in zip((20, 30), models, strict=True):
        torch.save(model.state_dict(), tmp_path / f"m/step-{step}.pt")
    x = Windows(
        torch.randint(0, 5, (n, 128)),
        torch.randint(0, 256, (n, 128, 8)),
        torch.full((n, 128), 8),
        torch.rand(n, 128, 2),
    )
    cpu = torch.device("cpu")
    score_one = retest.scorer(rr, tmp_path, {"test": x}, vocab, cpu)
    for name, step, model in (("m", 20, models[0]), ("m@last", 30, models[1])):
        got = score_one(name, {"run": "m", "step": step})
        assert set(got) == {"test|fill", "test|head"}
        with torch.inference_mode():
            msg = model.eval().pack_outputs(x, messages=True)[2].numpy()
        assert msg.shape == (n, 128)
        want = np.sort(msg, axis=1)[:, -5:].mean(axis=1)
        np.testing.assert_allclose(got["test|head"], want, rtol=1e-5, atol=1e-6)


def test_the_scorer_reads_old_models_by_their_name(tmp_path):
    """2.3-18 的紀錄沒有 ``run``，照舊用名字當資料夾。"""
    seen = []
    rr = types.SimpleNamespace(
        load=lambda path, step, vocab, device: (seen.append((path, step)), True, True),
        fm_train=types.SimpleNamespace(score_windows=lambda *a, **k: {"head": 1}),
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)),
    )
    score_one = retest.scorer(rr, tmp_path, {"test": 0}, None, None)
    assert score_one("a/b", {"step": 3}) == {"test|head": 1}
    assert seen == [(tmp_path / "a/b", 3)]
