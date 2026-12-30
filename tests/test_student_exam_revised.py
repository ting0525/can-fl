"""2.3-22 期末考那一邊：判定、並列、名單、核對、B1／B2。全部是自己造的假分數、假模型。

舊規則不變的證明：``tests/frozen_2_3_18/`` 是改之前的 ``student_gates.py`` 和 ``gates.py``，
同一份假輸入兩邊各跑一次，輸出要逐位元相同。
"""

import ast
import copy
import importlib
import importlib.util
import itertools
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import canfl.student
from canfl.student import gates
from canfl.student.gates import CLEAN_COUNTS, FAIL, PASS, SEEDS, UNCLEAR, GateError

REPO = Path(__file__).resolve().parents[1]
SCRIPTS, DOCS = REPO / "scripts", REPO / "docs/steps"
FROZEN = Path(__file__).parent / "frozen_2_3_18"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
NAMES = list(CLEAN_COUNTS)
BANNED = ("夠用", "不亂報", "原本的四關全過", "good_enough", "請教授", "由教授決定")
sys.path.insert(0, str(SCRIPTS))
exam = importlib.import_module("student_exam")
cli = importlib.import_module("student_gates")
cmp = importlib.import_module("student_teacher_compare")


def no_banned_words(*texts):
    for text in texts:
        assert not [w for w in BANNED if w in text]


# ---- 判定的函式 ----


def models(auroc=0.0, tpr1=0.0, own=0.0, fpr=0.0, alarms=None):
    """5 個種子的假成績；每一項可以給一個數字，或 5 個。"""

    def five(x):
        return [x] * 5 if np.isscalar(x) else list(x)

    alarms = alarms or {}
    rows = zip(five(auroc), five(tpr1), five(own), five(fpr), strict=True)
    return {
        s: {
            "auroc10": a,
            "tpr10_at_fpr1": t,
            "tpr10_own": o,
            "fpr_own": f,
            "false_alarms_own_by_file": {n: alarms.get(n, [0] * 5)[s] for n in NAMES},
        }
        for s, (a, t, o, f) in enumerate(rows)
    }


LABELS = models(auroc=0.99, tpr1=0.9, own=0.9, fpr=0.02)
NONE = models(auroc=0.9, tpr1=0.4, own=0.4)
GOOD = {"auroc": 0.99, "tpr1": 0.9, "own": 0.9, "fpr": 0.02}
WIDE = [0.96, 1.0, 0.96, 1.0, 1.0]  # 減 0.99：平均 −0.006，區間下限遠低於 −0.01
SHAKY = [0.95, 0.41, 0.95, 0.41, 0.41]  # 減 0.4：平均是正的，下限在 0 以下


def judged(reopened=False, **change):
    return gates.judge_revised(models(**GOOD | change), LABELS, NONE, True, reopened)


@pytest.mark.parametrize(
    ("change", "failed", "unclear", "action"),
    [
        ({}, [], [], "finalize"),
        ({"auroc": WIDE}, [], ["gate1"], "keep_provisional"),
        ({"tpr1": SHAKY}, [], ["gate2"], "keep_provisional"),
        ({"auroc": WIDE, "tpr1": SHAKY}, [], ["gate1", "gate2"], "keep_provisional"),
        # 分不出來，加上另一項失敗：是失敗，不是暫定
        ({"auroc": WIDE, "fpr": 0.05}, ["gate4"], ["gate1"], "reopen_teacher"),
        ({"tpr1": SHAKY, "own": 0.4}, ["gate3b"], ["gate2"], "reopen_teacher"),
        ({"auroc": 0.97}, ["gate1"], [], "reopen_teacher"),
        ({"tpr1": 0.4}, ["gate2"], [], "reopen_teacher"),
        ({"own": 0.4}, ["gate3b"], [], "reopen_teacher"),
        ({"fpr": 0.05}, ["gate4"], [], "reopen_teacher"),
    ],
)
@pytest.mark.parametrize("reopened", [False, True])
def test_every_row_of_the_registered_table(change, failed, unclear, action, reopened):
    j = judged(reopened, **change)
    now = j["revised"]
    if action == "reopen_teacher" and reopened:
        action = "drop_teacher"
    assert (now["failed"], now["unclear"], now["action"]) == (failed, unclear, action)
    want = {"finalize": "研究用的訓練方法定案", "keep_provisional": "暫定版"}
    assert now["conclusion"] == want.get(action, "沒過")
    assert now["all_four_passed"] == (action == "finalize") == bool(now["paper_words"])
    assert ("拿掉老師模型" in now["text"]) == (action == "drop_teacher")
    if failed:
        assert "照 2.2-28 處理老師模型" in now["text"] and "不換另一版補救" in now["text"]
    no_banned_words(json.dumps(j, ensure_ascii=False), str(gates.comparison_rows(j)))


@pytest.mark.parametrize("reopened", [False, True])
def test_all_combinations_have_exactly_one_conclusion(reopened):
    choices = [(PASS, UNCLEAR, FAIL)] * 2 + [(PASS, FAIL)] * 2
    for values in itertools.product(*choices):
        got = gates.decide_revised(
            dict(zip(gates.REVISED_PARTS, values, strict=True)), True, reopened
        )
        rules = {
            "沒過": FAIL in values,
            "暫定版": FAIL not in values and UNCLEAR in values,
            "研究用的訓練方法定案": set(values) == {PASS},
        }
        assert [k for k, hit in rules.items() if hit] == [got["conclusion"]]
        no_banned_words(str(got))


def test_decide_revised_refuses_wrong_input():
    good = dict.fromkeys(gates.REVISED_PARTS, PASS)
    for parts, changed, reopened, match in (
        (good, False, False, "student_changed"),
        (good, "yes", False, "student_changed"),
        (good, True, None, "teacher_reopened"),
        (good | {"gate3a": PASS}, True, False, "只判"),  # 第三關甲不能進來
        ({k: v for k, v in good.items() if k != "gate4"}, True, False, "只判"),
        (good | {"gate4": UNCLEAR}, True, False, "gate4"),
        (good | {"gate3b": UNCLEAR}, True, False, "gate3b"),
    ):
        with pytest.raises(GateError, match=match):
            gates.decide_revised(parts, changed, reopened)
    with pytest.raises(GateError):
        gates.judge_revised(models(**GOOD), LABELS, NONE, False, False)


LIMITS = {
    "correlated_signal_attack_3_masquerade": 15,
    "max_engine_coolant_temp_attack_masquerade": 129,
    "max_speedometer_attack_2_masquerade": 75,
    "reverse_light_off_attack_1_masquerade": 97,
    "reverse_light_on_attack_1_masquerade": 144,
}


def spread(total, name=NAMES[1]):
    """把誤報窗數分給 5 次。"""
    return {name: [total // 5 + (i < total % 5) for i in range(5)]}


@pytest.mark.parametrize(
    ("alarms", "within"),
    [
        ({NAMES[1]: spread(100)[NAMES[1]], NAMES[4]: spread(65)[NAMES[1]]}, True),  # 合計 165
        ({NAMES[1]: spread(100)[NAMES[1]], NAMES[4]: spread(66)[NAMES[1]]}, False),  # 合計 166
        # 每一檔的上限照 2.2-28 直接寫死，不從程式讀
        *((spread(n, f), True) for f, n in LIMITS.items()),  # 每一檔剛好在上限
        *((spread(n + 1, f), False) for f, n in LIMITS.items()),  # 超過 1 窗
    ],
)
def test_gate3a_is_reported_but_never_changes_the_conclusion(alarms, within):
    j, quiet = judged(alarms=alarms), judged()
    total = sum(map(sum, alarms.values()))
    assert j["original"]["parts"]["gate3a"] == (PASS if within else FAIL)
    assert j["original"]["all_four_passed"] == within
    assert j["gate3a_report_only"]["false_alarms"] == total
    assert j["gate3a_report_only"]["rate"] == total / 6605
    assert j["gate3a_report_only"]["within_original_limit"] == within
    drop = "paper_words"
    now, before = ({k: v for k, v in x["revised"].items() if k != drop} for x in (j, quiet))
    assert now == before and now["action"] == "finalize"
    assert ("也符合原本第三關甲的上限" in j["revised"][drop]) == within
    rows = {r[0]: r for r in gates.comparison_rows(j)}
    assert rows["第三關甲"][2].startswith("過（" if within else "沒過（")
    assert "165 窗" in rows["第三關甲"][2] and rows["第三關甲"][3] == "只報"
    assert f"共 {total} 窗" in rows["第三關甲"][1]
    assert rows["整體"][2:] == [
        f"原本的四關：{'全過' if within else '沒有全過'}",
        "修訂後的四項：全過",
    ]
    if len(alarms) == 1 and not within:
        assert f"`{next(iter(alarms))}` {total} 窗" in rows["第三關甲"][1]


def test_comparison_table_has_the_registered_shape():
    text = (DOCS / "2.3-22-exam-revision.md").read_text(encoding="utf-8")
    assert "| " + " | ".join(gates.COMPARISON_HEAD) + " |" in text
    lines = text.split("| " + " | ".join(gates.COMPARISON_HEAD) + " |")[1].splitlines()[2:8]
    rows = gates.comparison_rows(judged())
    assert [r[0] for r in rows] == [x.split("|")[1].strip() for x in lines]
    assert [r[3] for r in rows[:5]] == [x.split("|")[4].strip() for x in lines][:5]


def test_the_words_are_those_of_the_registration():
    text = (DOCS / "2.3-22-exam-revision.md").read_text(encoding="utf-8")
    words = [*cli.THREE_FACTS, *cli.NO_SWAP.split("。")[:-1], gates.WITHIN_LIMIT]
    words += [gates.PAPER_WORDS, "研究用的訓練方法定案", "維持暫定版，論文寫明證據不足"]
    words += [cmp.SCOPE.split("「")[1].split("」")[0], *cmp.S1_LIMIT.replace("`", "").split("，")]
    old = (DOCS / "2.3-18-student-retest.md").read_text(encoding="utf-8")
    assert cmp.S1_STEPS.removesuffix("。") in old
    plain = text.replace("`", "")
    assert not [w for w in words if w.replace("`", "") not in plain]
    table = (DOCS / "2.2-28-teacher-freeze-criteria.md").read_text(encoding="utf-8")
    for alarms, n in zip(gates.TEACHER_ALARMS.values(), CLEAN_COUNTS.values(), strict=True):
        assert re.search(rf"\| {n} \| {100 * alarms / n:.2f}% \|", table)
    assert f"{100 * sum(gates.TEACHER_ALARMS.values()) / 1321:.2f}%" == "1.97%"


# ---- 舊規則不變 ----


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    return spec, module


@pytest.fixture
def frozen(monkeypatch):
    """改之前的 ``student_gates.py``，用的也是改之前的 ``gates.py``。"""
    spec, old_gates = load("canfl.student.gates", FROZEN / "gates.py")
    spec.loader.exec_module(old_gates)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "canfl.student.gates", old_gates)
        m.setattr(canfl.student, "gates", old_gates)
        spec, old = load("student_gates_before", FROZEN / "student_gates.py")
        spec.loader.exec_module(old)
    assert old.gates is old_gates is not gates
    return old


def functions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {ast.unparse(n).split("\n")[0]: ast.dump(n) for n in tree.body}


def test_nothing_in_the_old_gates_was_changed():
    """舊的每一個常數、函式都原樣留著，新的只加在後面。"""
    old, new = functions(FROZEN / "gates.py"), functions(REPO / "src/canfl/student/gates.py")
    assert {k: new.get(k) for k in old} == old
    assert list(new)[: len(old)] == list(old)


SIZES = dict.fromkeys(range(1, 13), 200) | {0: 1000, 2: 43, 9: 43, 6: 254, 7: 150}
LABEL = np.repeat(list(SIZES), list(SIZES.values()))
EXTRA = 12
NOISY = 2.9  # 超過原本門檻（約 2.3），但比大部分攻擊窗低：只影響誤報，不影響偵測


def score_arrays(rng, comps, shift, before=0.0):
    out = {}
    for c in comps:
        out[f"cal_a|{c}"], out[f"cal_b|{c}"] = rng.normal(size=500), rng.normal(size=500)
        out[f"test|{c}"] = rng.normal(size=3090) + shift * (LABEL > 0)
        for name, n in CLEAN_COUNTS.items():
            x = rng.normal(size=n)
            x[: int(before * n)] = NOISY  # 攻擊開始前就亂報的比例
            out[f"rec|{name}|{c}"] = np.r_[x, np.full(EXTRA, 50.0)]
    return {k: v.astype(np.float32) for k, v in out.items()}


def write_shared(folder):
    """每個打分資料夾都一樣的 ``windows.npz``。"""
    (folder / "scores").mkdir(parents=True)
    np.savez(
        folder / "windows.npz",
        test_uid=np.arange(5000, 8090),
        test_label=LABEL.astype(np.int8),
        dev_uid=np.arange(100),
        cal_a_recording=np.full(500, "a"),
        cal_b_recording=np.full(500, "a"),
    )


def write_clean(path):
    clean = {"window": np.array(128), "margin_s": np.array(1.0)}
    for name, n in CLEAN_COUNTS.items():
        clean |= {f"{name}|index": np.arange(n), f"{name}|start": np.array(30.0)}
        clean |= {f"{name}|count": np.array(n), f"{name}|total": np.array(n + EXTRA)}
    np.savez(path, **clean)


def score_path(folder, run):
    return folder / "scores" / f"{run.replace('/', '__')}.npz"


@pytest.mark.parametrize(
    ("changed", "reopened", "before", "action"),
    [
        ("no", "no", 0.0, "finalize"),
        ("yes", "no", 0.05, "ask_professor"),
        ("no", "yes", 0.05, "revise_once"),
    ],
)
def test_the_old_rules_give_identical_files(tmp_path, frozen, changed, reopened, before, action):
    """用 ``2.3-18-groups.json`` 跑舊流程：改之前、改之後的兩個檔逐位元相同。"""
    path = DOCS / "2.3-18-groups.json"
    groups = json.loads(path.read_text(encoding="utf-8"))["groups"]
    shift = {"S1+score": 4.0, "C": 3.9, "S1": 1.0, "main": 3.0}
    rng, info = np.random.default_rng(5), {}
    write_shared(tmp_path / "eval")
    write_clean(tmp_path / "clean.npz")
    for group, spec in groups.items():
        comps = {"S1": ["fill"], "two-tables": ["head"]}.get(group, ["fill", "head"])
        for row in spec["runs"]:
            much = before if group in ("S1+score", "C") else 0
            z = score_arrays(rng, comps, shift.get(group, 2.0), much)
            np.savez(score_path(tmp_path / "eval", row["run"]), **z)
            info[row["run"]] = {"group": group, "size": "M", "seed": row.get("seed")}
    text = json.dumps({"smoke": False, "runs": info})
    (tmp_path / "eval/result.json").write_text(text, encoding="utf-8")
    argv = ["judge", "--eval-dir", tmp_path / "eval", "--clean", tmp_path / "clean.npz"]
    argv += ["--groups", path, "--standard-commit", COMMIT, "--student-changed", changed]
    argv = [str(a) for a in [*argv, "--teacher-reopened", reopened, "--out"]]
    for name, program in (("before", frozen), ("after", cli)):
        program.main([*argv, str(tmp_path / name)])
    a, b = ((tmp_path / d / "README.md").read_bytes() for d in ("before", "after"))
    assert a == b
    texts = [
        (tmp_path / d / "result.json").read_text(encoding="utf-8") for d in ("before", "after")
    ]
    # 只有「程式自己的 sha256」一定會不同，其他逐位元相同
    code = re.compile(r' "code_sha256": \{.*?\},\n', re.S)
    assert all(len(code.findall(t)) == 1 for t in texts)
    assert code.sub("", texts[0]) == code.sub("", texts[1])
    result = json.loads(texts[1])
    assert result["verdict"]["next_step"]["action"] == action and "rules" not in result


# ---- 名單 ----


def test_the_files_are_the_output_of_the_program(capsys):
    for op, file in (("models", "2.3-22-exam-models.txt"), ("groups", "2.3-22-groups.json")):
        exam.main([op])
        assert capsys.readouterr().out == (DOCS / file).read_text(encoding="utf-8")


def test_the_exam_list():
    names = exam.retest.read_expected(DOCS / "2.3-22-exam-models.txt")
    exam.check_list(names)
    assert len(names) == len(set(names)) == 193 + 20
    selected = [n for n in names if not n.endswith("@last")]
    final = {n.rsplit("/", 1)[1] for n in names if n.startswith("student-final-20261231/runs/")}
    assert final == set(exam.final.names()) and len(final) == 65
    old = (DOCS / "2.3-18-exam-models.txt").read_text(encoding="utf-8").split()
    assert len(old) == 103 and set(old) <= set(selected)
    dense = {n for n in selected if n.startswith("student-dense-20261229/")}
    root = "student-dense-20261229/runs"
    want = {f"{root}/S1+dense-M-s{s}" for s in SEEDS} | {
        f"{root}/main-dense-M-s{s}" for s in (3, 4)
    }
    assert dense == want
    held = {n for n in selected if n.startswith("student-rerun-20261219/loo/s-")}
    assert len(held) == 18 and 7 + 65 + 18 + 103 == len(selected)
    for change in (names[:-1], [*names, "x"], [names[1], names[0], *names[2:]]):
        with pytest.raises(SystemExit, match="登記的 213 個不一樣"):
            exam.check_list(change)


def test_the_groups_agree_with_the_list_and_with_the_old_groups():
    doc = json.loads((DOCS / "2.3-22-groups.json").read_text(encoding="utf-8"))
    names = exam.retest.read_expected(DOCS / "2.3-22-exam-models.txt")
    used = [r["run"] for g in doc["groups"].values() for r in g["runs"]]
    assert len(used) == len(set(used)) == 12 * 5 + 1
    assert set(used) - set(names) == {*exam.reused_models(), "two-tables"}
    assert len(exam.reused_models()) == 15 and not set(exam.reused_models()) & set(names)
    assert doc["gates"] == {"teacher": "S1+dense", "labels": "C", "none": "S1"}
    old = json.loads((DOCS / "2.3-18-groups.json").read_text(encoding="utf-8"))["groups"]
    assert all(doc["groups"][g] == old[g] for g in old)
    known = exam.selected_models() | exam.reused_models() | exam.last_models()
    for name, spec in doc["groups"].items():
        for row in spec["runs"]:
            if name == "two-tables":
                continue
            m = known[row["run"]]
            assert (f"{m.group}{'@last' if name.endswith('@last') else ''}", m.seed) == (
                name,
                row["seed"],
            )
            assert m.family is None


def test_names_are_looked_up_and_never_guessed():
    known = exam.selected_models()
    m = known["student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s4"]
    assert (m.group, m.trained_as, m.seed, m.family, m.source) == (
        *("T-S1+dense", "S1+dense", 4),
        *("max_speedometer", "tables"),
    )
    m = known["student-rerun-20261219/loo/s-reverse_light_on-dense-s2"]
    assert (m.group, m.trained_as, m.seed, m.family) == (
        *("main-dense", "main-dense", 2),
        "reverse_light_on",
    )
    assert exam.reused_models()["student-rerun-20261219/seen/s-dense-s1"].group == "main-dense"
    # 2.3-18 的程式認不得新的名稱就說認不得，不會讀成別的組
    for name in ("main-dense-M-s3", "T-S1+dense-held-fuzzing-M-s0", "S1+dense-M-s0", "dense-M-s0"):
        assert exam.retest.parse_name(f"x/{name}") is None
        with pytest.raises(ValueError, match="not one of"):
            exam.tables_cli.describe_inputs(name, None)
    with pytest.raises(GateError, match="不是登記的應考模型"):
        exam.locate("student-dense-20261229/runs/S1+dense-shuffled-M-s0", {})


# ---- 從頭到尾：四個打分資料夾 ----


def info_of(name, model):
    last = name.endswith("@last")
    step = exam.LAST_STEP[model.trained_as]
    chosen = 10557 if model.trained_as == "S1" else 11709
    return {
        "group": model.trained_as,
        "size": "M",
        "seed": model.seed,
        "held_family": model.family,
        "run": model.run,
        "exam_group": model.group,
        "score_source": model.source,
        "checkpoint": "last" if last else "selected",
        "selected_step": chosen,
        "step": step if last else chosen,
        "config_sha256": f"config {model.run}",
        "metrics_sha256": f"metrics {model.run}",
        "checkpoint_sha256": f"{model.run} {step if last else chosen}",
    }


SHIFT = {"S1+dense": 4.0, "C": 3.9, "S1": 1.0, "main-dense": 4.1, "S1+score": 3.0, "main": 3.2}
KINDS = ("selected", "last", "two-tables", "old")


@pytest.fixture(scope="session")
def spare(tmp_path_factory):
    """這次考試的 229 個分數檔各一份，每個都不同：{模型: (檔案, sha256)}。測試只複製，不改它。"""
    folder, rng = tmp_path_factory.mktemp("spare"), np.random.default_rng(77)
    out = {}
    for i, (run, comps) in enumerate(exam.all_scores()):
        path = folder / f"{i}.npz"
        np.savez(path, **score_arrays(rng, comps, 1.0))
        out[run] = path, cli.sha(path)
    return out


class Fake:
    """一整套假的打分資料夾。測試先改內容，再呼叫 ``judge``。

    ``files`` 是測試自己造的分數；其他沒有列到的模型，寫檔時從 ``spare`` 複製一份。
    """

    def __init__(self, tmp_path, spare):
        self.dir, self.out, self.spare = tmp_path, tmp_path / "out", spare
        rng = np.random.default_rng(11)
        self.doc = self.groups()
        chosen, reused, last = exam.selected_models(), exam.reused_models(), exam.last_models()
        common = {"smoke": False, "calibration_sha256": "cal"}
        programs = exam.programs()
        new = common | {"rules": "2.3-22", "old_lock_sha256": "lock", "programs": programs}
        new |= {"script_sha256": programs[exam.SCORER], "exam_script_sha256": programs[exam.EXAM]}
        old = {n: info_of(n, m) for n, m in reused.items()}
        self.results = {
            "selected": new
            | {"checkpoint": "selected", "runs": {n: info_of(n, m) for n, m in chosen.items()}}
            | {"reused": old},
            "last": new
            | {"checkpoint": "last", "runs": {n: info_of(n, m) for n, m in last.items()}}
            | {"reused": old},
            "two-tables": common | {"runs": {"two-tables": {"group": "two-tables", "size": None}}},
        }
        keys = ("group", "size", "seed", "held_family", "step")
        self.results["old"] = {"smoke": False, "lock_sha256": "lock"}
        self.results["old"]["runs"] = {n: {k: x[k] for k in keys} for n, x in old.items()}
        self.plan = {}  # 要跟 result.json 不一樣的 plan.json
        keys = ("rules", "calibration_sha256", "old_lock_sha256", "programs")
        self.lock = {k: new[k] for k in keys} | {"reused": old}
        self.lock |= {k: self.results[k]["runs"] for k in ("selected", "last")} | {"weights": {}}
        self.lock = copy.deepcopy(self.lock)  # 之後改打分紀錄，不會連鎖定檔一起改
        self.with_lock = True
        self.before_lock, self.after_lock = [], []  # 鎖定以前、打完分以後對檔案做的事
        self.files = {kind: {} for kind in KINDS}
        for name, spec in self.doc["groups"].items():
            group = name.removesuffix("@last")
            comps = {"S1": ["fill"], "two-tables": ["head"]}.get(group, ["fill", "head"])
            for row in spec["runs"]:
                run = row["run"]
                z = score_arrays(rng, comps, SHIFT.get(group, 2.0))
                self.files[self.kind_of(run)][run] = z
        # 只練填空的，挑中的就是最後一步：兩份分數本來就一樣
        for s in SEEDS:
            run = exam.mock.run_path("S1", s)
            self.files["last"][f"{run}@last"] = self.files[self.kind_of(run)][run]
        self.empty = False  # 讀分數以前就該停的測試，分數檔放空的就好
        self.kinds = list(KINDS)
        self.changed, self.reopened = "yes", "no"

    @staticmethod
    def groups():
        return json.loads((DOCS / "2.3-22-groups.json").read_text(encoding="utf-8"))

    @staticmethod
    def kind_of(run):
        if run == "two-tables":
            return run
        if run.endswith("@last"):
            return "last"
        return "old" if run in exam.reused_models() else "selected"

    def noisy(self, group, share):
        """這一組在攻擊開始前就亂報的比例。"""
        for row in self.doc["groups"][group]["runs"]:
            z = self.files[self.kind_of(row["run"])][row["run"]]
            for (name, n), c in itertools.product(CLEAN_COUNTS.items(), ("fill", "head")):
                z[f"rec|{name}|{c}"][: int(share * n)] = NOISY

    def choose_step(self, run, step):
        """這個模型挑中的步數：打分紀錄和鎖定檔一起改。"""
        self.arrays(run)
        change = {"step": step, "selected_step": step, "checkpoint_sha256": f"{run} {step}"}
        for doc in (self.results["selected"]["runs"], self.lock["selected"]):
            doc[run] |= change

    def arrays(self, run):
        """這個模型的分數（可以改）。"""
        rows = self.files[self.kind_of(run)]
        if run not in rows:
            with np.load(self.spare[run][0]) as z:
                rows[run] = {k: z[k] for k in z.files}
        return rows[run]

    def file(self, run):
        return score_path(self.dir / self.kind_of(run), run)

    def swap(self, a, b):
        """兩個分數檔的內容對調；檔名、紀錄都不動。"""
        one, two = self.file(a).read_bytes(), self.file(b).read_bytes()
        self.file(a).write_bytes(two)
        self.file(b).write_bytes(one)

    def write_lock(self):
        for change in self.before_lock:
            change(self)
        saved = {n: self.file(n) for n in self.lock["reused"]}
        saved = {n: {"sha256": cli.sha(f)} for n, f in saved.items() if f.is_file()}
        saved |= {n: {"sha256": "x"} for n in self.lock["reused"] if n not in saved}
        path = self.dir / "model-lock.json"
        path.write_text(json.dumps(self.lock | {"reused_scores": saved}), encoding="utf-8")
        return cli.sha(path)

    def write(self):
        write_clean(self.dir / "clean.npz")
        kinds = sorted(self.kinds, key=lambda k: k != "old")  # 12/19 的先有，鎖定以後才打分
        for kind in kinds:
            folder = self.dir / kind
            write_shared(folder)
            for run, z in self.files[kind].items():
                if self.empty:
                    score_path(folder, run).touch()
                else:
                    np.savez(score_path(folder, run), **z)
            more = [n for n in self.spare if self.kind_of(n) == kind and n not in self.files[kind]]
            for run in more if not self.empty else ():
                shutil.copyfile(self.spare[run][0], score_path(folder, run))
            if kind == "old":
                made = self.write_lock()
            elif "old" not in kinds and kind == kinds[0]:
                made = "x"
            doc = self.results[kind]
            if kind in ("selected", "last"):
                doc = {"model_lock_sha256": made} | doc
            (folder / "result.json").write_text(json.dumps(doc), encoding="utf-8")
            if kind in ("selected", "last"):
                plan = json.dumps(self.plan.get(kind, doc))
                (folder / "plan.json").write_text(plan, encoding="utf-8")
            if kind != "old":
                saved = {r: cli.sha(score_path(folder, r)) for r in self.files[kind]}
                saved |= {r: self.spare[r][1] for r in more}
                (folder / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
        (self.dir / "groups.json").write_text(json.dumps(self.doc), encoding="utf-8")
        for change in self.after_lock:
            change(self)

    def judge(self, *extra):
        self.write()
        argv = ["judge", "--eval-dir", *(self.dir / k for k in self.kinds)]
        argv += ["--clean", self.dir / "clean.npz", "--groups", self.dir / "groups.json"]
        argv += ["--standard-commit", COMMIT, "--student-changed", self.changed]
        argv += ["--teacher-reopened", self.reopened, "--out", self.out, *extra]
        argv += ["--model-lock", self.dir / "model-lock.json"] if self.with_lock else []
        cli.main([str(a) for a in argv])
        page = (self.out / "README.md").read_text(encoding="utf-8")
        return json.loads((self.out / "result.json").read_text(encoding="utf-8")), page

    def stops(self, match, *extra):
        with pytest.raises(SystemExit, match=match):
            self.judge(*extra)
        assert not self.out.exists()


@pytest.fixture
def fake(tmp_path, spare):
    return Fake(tmp_path, spare)


def test_original_fails_and_revised_passes(fake, capsys):
    """第三關甲超過原本的上限，其他都過：兩句話都要在，而且沒有不能說的詞。"""
    fake.noisy("S1+dense", 0.08)
    fake.noisy("C", 0.08)
    early = "student-final-20261231/runs/S1+dense-held-fuzzing-M-s2"
    fake.choose_step(early, 10557)
    r, page = fake.judge()
    v = r["verdict"]
    assert v["original"]["failed"] == ["gate3a"] and not v["original"]["all_four_passed"]
    assert v["revised"]["all_four_passed"] and v["revised"]["action"] == "finalize"
    printed = capsys.readouterr().out
    for text in (page, printed):
        assert "原本的四關：**沒有全過**（沒過的：第三關甲）" in text
        assert "修訂後的四項：**全過**" in text and "都要寫進摘要或主要結論" in text
        no_banned_words(text)
    no_banned_words((fake.out / "result.json").read_text(encoding="utf-8"))
    assert "也符合原本第三關甲的上限" not in page and gates.PAPER_WORDS in page
    assert all(x in page for x in (*cli.THREE_FACTS, cli.GATE4_WEAKNESS, cli.NO_SWAP))
    for row in r["comparison_table"]:
        assert "| " + " | ".join(row) + " |" in page
    # 第三關甲的實測：跟分數檔直接數的一樣
    rows = r["metrics"]["q_align"]["S1+dense"]
    total = sum(sum(m["false_alarms_own_by_file"].values()) for m in rows.values())
    assert v["gate3a_report_only"]["false_alarms"] == total > 165
    section = page.split("## 第三關甲")[1].split("\n## ")[0]
    assert f"{total} 窗，{100 * total / 6605:.2f}%；老師模型自己在同一批窗是 1.97%" in section
    assert "| 2.26% | 129 |" in section and "| 1.97% | 165 | 是 |" in section
    # 並列的組：都有數字，都不寫過或沒過
    assert set(r["report_only"]) == {
        *("main-dense", "S1+score", "main", "S1+dense@last", "main-dense@last"),
    }
    assert '"verdict"' not in json.dumps(r["report_only"])
    m = r["metrics"]["q_align"]
    want = [m["S1+dense"][s]["auroc10"] - m["main-dense"][s]["auroc10"] for s in "01234"]
    cost = r["teacher_minus_other"]["q_align"]["main-dense"]["auroc10"]
    assert cost["diffs"] == pytest.approx(want, abs=1e-12)
    assert "`S1+dense` 減 `main-dense`" in page
    want = [m["S1+dense@last"][s]["auroc10"] - m["C@last"][s]["auroc10"] for s in "01234"]
    last = r["report_only"]["S1+dense@last"]["gates"]["gate1"]["auroc10"]["diffs"]
    assert last == pytest.approx(want, abs=1e-12)
    assert "減 `C@last`，10 類 AUROC" in page
    assert page.count("對照用的是最後一步的 `C@last`、`S1@last`，不是挑中的存檔。") == 2
    assert "12/19 的考卷分數沒有更早的雜湊可比，從這次鎖定起才受保護" in page
    # 沿用 12/19 分數的 15 個，逐一列出
    assert set(r["reused_scores"]) == set(exam.reused_models()) and len(r["reused_scores"]) == 15
    section = page.split("## 沿用 12/19 分數的 15 個模型")[1].split("\n## ")[0]
    assert all(f"| `{n}` |" in section for n in exam.reused_models())
    assert r["same_scores"] == [] and "這次沒有這種情況" in page
    # 步數
    assert len(r["exam_steps"]) == 193 + 15
    assert [x["run"] for x in r["exam_steps"] if x["before_scores"]] == [early]
    row = next(x for x in page.splitlines() if x.startswith(f"| `{early}`"))
    assert "10557" in row and "還沒開始教分數" in row
    widths = [x.count("|") for x in page.splitlines()]
    for a, b in zip(widths, widths[1:], strict=False):  # 同一張表每列欄數相同
        assert a == b or 0 in (a, b)


def test_side_groups_cannot_rescue_or_hurt_the_main_version(fake):
    """main-dense、最後一步都很好，主版本亂報又比標籤教的多：結論還是沒過。"""
    fake.noisy("S1+dense", 0.06)
    fake.reopened = "yes"
    r, page = fake.judge()
    v = r["verdict"]
    assert v["revised"]["failed"] == ["gate4"] and v["revised"]["action"] == "drop_teacher"
    assert r["report_only"]["main-dense"]["gates"]["gate4"]["fpr_pp"]["mean"] < 2
    assert "結論：**沒過**" in page and "拿掉老師模型" in page
    no_banned_words(page, json.dumps(r, ensure_ascii=False))


def test_everything_passes(fake):
    r, page = fake.judge()
    v = r["verdict"]
    assert v["original"]["all_four_passed"] and v["revised"]["all_four_passed"]
    assert gates.WITHIN_LIMIT in page and "都要寫進摘要" not in page
    no_banned_words(page, json.dumps(r, ensure_ascii=False))


# ---- 拒絕 ----


def roles(**change):
    def edit(fake):
        fake.doc["gates"] |= change

    return edit


def drop_seed(fake):
    fake.doc["groups"]["S1+dense"]["runs"].pop()


def add_seed(fake):
    rows = fake.doc["groups"]["S1+dense"]["runs"]
    rows.append({"seed": 5, "run": "student-why-20261230/runs/S1+dense-M-s5"})


def swap_in(group):
    """把並列的組的模型，寫進主判那一組。"""

    def edit(fake):
        g = fake.doc["groups"]
        g["S1+dense"], g[group] = g[group], g["S1+dense"]

    return edit


def rename_last(fake):
    """最後一步的分數檔改名、搬到挑中存檔的資料夾。"""
    run = exam.mock.run_path("S1+dense", 0)
    fake.files["selected"][run] = fake.files["last"].pop(f"{run}@last")


def record(kind, run, **change):
    def edit(fake):
        fake.results[kind]["runs"][run] |= change

    return edit


def field(kind, **change):
    def edit(fake):
        fake.results[kind] |= change

    return edit


def without(kind):
    return lambda fake: fake.kinds.remove(kind)


def set_state(**change):
    return lambda fake: fake.__dict__.update(change)


def other_plan(fake):
    fake.plan["selected"] = fake.results["selected"] | {"calibration_sha256": "other"}


def without_lock(fake):
    fake.with_lock = False


def other_lock(fake):
    fake.results["last"]["model_lock_sha256"] = "x"


def lock_field(**change):
    return lambda fake: fake.lock.update(change)


def lock_drops_a_model(fake):
    fake.lock["selected"].pop(MAIN0)


def old_step(fake):
    fake.results["old"]["runs"][exam.mock.run_path("C", 0)]["step"] = 1


def copy_scores(fake):
    a, b = (exam.mock.run_path("S1+dense", s) for s in (0, 1))
    fake.files["selected"][b] = fake.files["selected"][a]


def same_scores_other_step(fake):
    run = exam.mock.run_path("S1+dense", 0)  # 挑中的是第 11,709 步，最後一步是 12,605
    fake.files["last"][f"{run}@last"] = fake.files["selected"][run]


MAIN0 = "student-dense-20261229/runs/S1+dense-M-s0"
REFUSED = {
    "舊教法當主判": (roles(teacher="S1+score"), "gates 只能是"),
    "main-dense 當主判": (roles(teacher="main-dense"), "gates 只能是"),
    "最後一步當主判": (roles(teacher="S1+dense@last"), "gates 只能是"),
    "對照換成最後一步": (roles(labels="C@last"), "gates 只能是"),
    "少一個種子": (drop_seed, "少了': \\[4\\]"),
    "多一個種子": (add_seed, "多了': \\[5\\]"),
    "main-dense 的模型寫進主判": (swap_in("main-dense"), "登記的不一樣：.*S1\\+dense"),
    "最後一步的模型寫進主判": (swap_in("S1+dense@last"), "登記的不一樣"),
    "兩張表教的寫進主判": (swap_in("tables-S1+score"), "分數種類和 5 個種子是固定的"),
    "最後一步的檔搬進挑中的": (rename_last, "找不到"),
    "紀錄寫的是最後一步": (record("selected", MAIN0, checkpoint="last"), "checkpoint 是 last"),
    "步數不是挑中的": (record("selected", MAIN0, step=12605), "step 是 12605"),
    "最後一步的步數不對": (record("last", f"{MAIN0}@last", step=11709), "step 是 11709"),
    "分數其實是兩張表給的": (record("selected", MAIN0, score_source="tables"), "score_source"),
    "藏起過一類": (record("selected", MAIN0, held_family="fuzzing"), "held_family"),
    "資料夾的種類寫錯": (field("last", checkpoint="selected"), "名單不一樣"),
    "沒給最後一步的": (without("last"), "找不到"),
    "沒給 12/19 的": (without("old"), "找不到"),
    "試跑": (field("selected", smoke=True), "smoke"),
    "兩次考試的鎖定檔不同": (other_lock, "不是同一次考試"),
    "沒給模型鎖定檔": (without_lock, "要給 --model-lock"),
    "鎖定檔是別的規則": (lock_field(rules="2.3-18"), "不是 2.3-22 的模型鎖定檔"),
    "鎖定檔少一個模型": (lock_drops_a_model, "selected 的名單跟登記的不一樣"),
    # Codex 的反例：步數和挑中的步數一起改、最後一步紀錄的挑中步數、兩次打分的程式不同
    "步數一起改成 42": (
        record("selected", MAIN0, step=42, selected_step=42),
        "S1\\+dense-M-s0 的 ",
    ),
    "最後一步紀錄的挑中步數": (
        record("last", f"{MAIN0}@last", selected_step=11837),
        "@last 的 selected_step",
    ),
    "挑中的和最後一步用不同的打分程式": (field("last", script_sha256="x"), "一樣：script_sha256"),
    "兩次都用別的核對程式": (field("selected", exam_script_sha256="x"), "一樣：exam_script"),
    "打分的其他程式不同": (field("selected", programs={}), "一樣：programs"),
    "權重不是鎖定的": (record("selected", MAIN0, checkpoint_sha256="x"), "的 checkpoint_sha256"),
    "設定檔不是鎖定的": (record("selected", MAIN0, config_sha256="x"), "的 config_sha256"),
    "訓練紀錄不是鎖定的": (record("last", f"{MAIN0}@last", metrics_sha256="x"), "metrics_sha256"),
    "不是同一次 12/19": (field("old", lock_sha256="x"), "不是同一次"),
    "plan 和 result 不同": (other_plan, "plan.json 和 result.json 不一樣"),
    "沿用的模型步數不同": (old_step, "12/19 的打分紀錄"),
    "分數檔重複": (copy_scores, "一模一樣"),
    "兩個不同的存檔分數一樣": (same_scores_other_step, "一模一樣"),
    "學生模型沒算改過": (set_state(changed="no"), "--student-changed 要是 yes"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_refuses(fake, name):
    """讀分數以前就停；只有「分數一樣」的兩種要讀了才知道。"""
    change, match = REFUSED[name]
    change(fake)
    fake.empty = match != "一模一樣"
    fake.stops(match)


def test_refuses_skipping_the_records(fake):
    fake.empty = True
    fake.stops("--no-eval-result", "--no-eval-result")


def test_refuses_unknown_rules(fake):
    fake.doc["rules"], fake.empty = "2.3-23", True
    fake.stops("只認得 2.3-22")


def test_refuses_the_new_groups_without_the_rules_field(fake):
    """漏寫 ``rules`` 不會悄悄用舊規則判新的主角。"""
    del fake.doc["rules"]
    fake.empty, fake.with_lock = True, False
    fake.stops("scores 要寫")


# ---- 分數檔換過（Codex 的反例；修之前都判得出結果） ----

OLD_C, OLD_DENSE = (exam.mock.run_path(g, 0) for g in ("C", "main-dense"))


def recordings_from_the_last_step(fake):
    """只把 12/19 ``C`` 的整段錄製分數，換成最後一步的；校準窗、考卷的都不動。"""
    for s in SEEDS[:3]:
        run = exam.mock.run_path("C", s)
        with np.load(fake.file(run)) as z:
            mine = {k: z[k] for k in z.files}
        theirs = fake.files["last"][f"{run}@last"]
        np.savez(fake.file(run), **{k: theirs[k] if "rec|" in k else v for k, v in mine.items()})


def swap_old_files(fake):
    for s in SEEDS[:3]:
        fake.swap(*(exam.mock.run_path(g, s) for g in ("C", "main-dense")))


def swap_new_files(fake):
    fake.swap(MAIN0, exam.mock.run_path("S1+dense", 1))


def test_old_score_files_cannot_change_after_the_lock(fake):
    fake.after_lock.append(swap_old_files)
    fake.stops("sha256 不一樣")


@pytest.mark.parametrize("when", ["after_lock", "before_lock"])
def test_recordings_of_another_checkpoint_are_found(fake, when):
    """鎖定以後換，雜湊不對；鎖定以前就換了，也看得出整段錄製的分數跟最後一步的重複。"""
    getattr(fake, when).append(recordings_from_the_last_step)
    fake.stops("sha256 不一樣" if when == "after_lock" else r"的 rec\|.* 分數一模一樣")


def test_new_score_files_cannot_be_exchanged(fake):
    """檔案都在、每個檔都讀得到，只是內容互換。"""
    fake.after_lock.append(swap_new_files)
    fake.stops("sha256 不一樣")


@pytest.mark.parametrize("kind", ["selected", "last", "two-tables"])
def test_every_new_folder_needs_its_hashes(fake, kind):
    fake.after_lock.append(lambda f: (f.dir / kind / "scores.json").unlink())
    fake.stops("沒有 scores.json")


# ---- 合法的相同分數（到第 10,557 步還沒開始教分數） ----

TABLES1 = "student-final-20261231/runs/T-S1+dense-M-s1"
MAIN1 = "student-dense-20261229/runs/S1+dense-M-s1"


def same_scores(fake, a, b, steps=(10557, 10557)):
    for run, step in zip((a, b), steps, strict=True):
        if fake.kind_of(run) == "selected":
            fake.choose_step(run, step)
    fake.files[fake.kind_of(b)][b] = dict(fake.arrays(a))


def same_section(page):
    return page.split("## 分數一模一樣的模型")[1].split("\n## ")[0]


RETEST = "student-retest-20261228/runs"
OLD_TEACHING3, OLD_TABLES3 = f"{RETEST}/S1+score-M-s3", f"{RETEST}/tables-S1+score-M-s3"
LABELS3, MAIN3 = f"{RETEST}/C-M-s3", "student-dense-20261229/runs/S1+dense-M-s3"
PARTS = ["cal_a", "cal_b", "test", *(f"rec|{n}" for n in NAMES)]
ALLOWED = {
    "新教法：老師模型和兩張表": (1, MAIN1, TABLES1),
    "舊教法：老師模型和兩張表": (3, OLD_TEACHING3, OLD_TABLES3),
    "真實標籤和舊教法": (3, LABELS3, OLD_TEACHING3),
}


@pytest.mark.parametrize("name", ALLOWED)
def test_models_picked_before_the_scores_are_taught_may_be_equal(fake, name):
    seed, *pair = ALLOWED[name]
    same_scores(fake, *pair)
    r, page = fake.judge()
    want = {"seed": seed, "step": 10557, "runs": sorted(pair), "note": "還沒開始教分數的存檔"}
    want |= {"same_parts": PARTS, "different_parts": []}
    assert r["same_scores"] == [want]
    section = same_section(page)
    assert all(x in section for x in (*pair, "還沒開始教分數的存檔", "10557"))
    assert "到第 10,557 步為止只練填空，同種子、同架構的訓練完全一樣" in section
    of = {row["run"]: g for g, spec in fake.doc["groups"].items() for row in spec["runs"]}
    one, two = (r["metrics"]["q_align"][of[run]] for run in pair)
    assert [one[str(s)] == two[str(s)] for s in SEEDS] == [s == seed for s in SEEDS]


def test_equal_scores_are_listed_by_who_equals_whom(fake):
    """同一個種子，兩種分數頭各有一組相同的，要分開列。"""
    same_scores(fake, OLD_TEACHING3, OLD_TABLES3)
    same_scores(fake, OLD_TEACHING3, LABELS3)
    tables = "student-final-20261231/runs/T-S1+dense-M-s3"
    same_scores(fake, MAIN3, tables)
    # 還沒教分數，兩種分數頭的填空那一欄也會一樣；整份不同，不算重複
    for part, x in fake.files["selected"][OLD_TEACHING3].items():
        if part.endswith("|fill"):
            fake.files["selected"][MAIN3][part] = fake.files["selected"][tables][part] = x
    r, _ = fake.judge()
    want = [sorted([MAIN3, tables]), sorted([OLD_TEACHING3, OLD_TABLES3, LABELS3])]
    assert [(x["seed"], x["runs"]) for x in r["same_scores"]] == [(3, x) for x in want]


def copy_part(fake, a, b, part):
    """``b`` 的 ``part`` 這一段換成 ``a`` 的。"""
    one, two = fake.arrays(a), fake.arrays(b)
    for comp in ("fill", "head"):
        two[f"{part}|{comp}"] = one[f"{part}|{comp}"]


def same_table(page):
    """README 那張表的每一列（拿掉表頭）。"""
    lines = [x for x in same_section(page).splitlines() if x.startswith("|")]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines]
    assert {len(x) for x in rows} == {6}
    assert rows[0] == ["種子", "步數", "模型", "相同的段落", "不同的段落", "註記"]
    return rows[2:]


def test_untaught_models_with_rounding_noise_are_computed_as_they_are(fake):
    """重跑訓練會有浮點誤差：條件都對、只有一段相同的照實算，寫明哪幾段相同、哪幾段不同。"""
    for run in (MAIN1, TABLES1):
        fake.choose_step(run, 10557)
    copy_part(fake, MAIN1, TABLES1, "cal_a")
    r, page = fake.judge()
    (row,) = r["same_scores"]
    assert row["runs"] == sorted([MAIN1, TABLES1])
    assert (row["same_parts"], row["different_parts"]) == (["cal_a"], PARTS[1:])
    (cells,) = same_table(page)
    assert cells[3] == "cal_a" and cells[4].startswith("cal_b、test、rec ")
    # 差照實算，不是 0；README 也不說是 0
    diffs = r["teacher_minus_other"]["q_align"]["T-S1+dense"]["auroc10"]["diffs"]
    assert all(d != 0 for d in diffs) and "差就是 0" not in page


def test_only_models_that_really_equal_each_other_share_a_row(fake):
    """A 和 B 的一段相同、B 和 C 的另一段相同：列成兩列，不能寫成三個都相同。"""
    a, b, c = OLD_TEACHING3, OLD_TABLES3, LABELS3
    for run in (a, b, c):
        fake.choose_step(run, 10557)
    copy_part(fake, a, b, "cal_a")
    copy_part(fake, b, c, "test")
    r, page = fake.judge()
    found = {tuple(x["runs"]): (x["same_parts"], x["different_parts"]) for x in r["same_scores"]}
    assert found == {
        tuple(sorted([a, b])): (["cal_a"], PARTS[1:]),
        tuple(sorted([b, c])): (["test"], [x for x in PARTS if x != "test"]),
    }
    assert len(same_table(page)) == 2


@pytest.mark.parametrize("part", ["cal_a", "test", f"rec|{NAMES[0]}"])
def test_one_equal_part_stops_models_that_were_taught(fake, part):
    copy_part(fake, MAIN1, TABLES1, part)  # 挑中的都是第 11,709 步
    fake.stops(f"的 {re.escape(part)} 分數一模一樣")


# ---- 兩支判定程式都查全部 229 個分數檔（Codex 的反例：各查各的，兩邊都沒比到） ----

ONLY_B2 = "student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s{}"
ACROSS = {  # 前一個只有四關會讀，後一個只有 B1／B2 會讀，都不合條件
    "最後一步的主判和藏起一類的": (f"{MAIN0}@last", ONLY_B2.format(0)),
    "真實標籤教的和藏起一類的": (LABELS3, f"{RETEST}/fuzzing-tables-S1+score-M-s4"),
}


def across(fake, name):
    a, b = ACROSS[name]
    fake.files[fake.kind_of(b)][b] = dict(fake.arrays(a))


def test_the_exam_has_229_score_files():
    rows = dict(exam.all_scores())
    assert len(rows) == len(exam.all_scores()) == 193 + 20 + 15 + 1
    assert rows["two-tables"] == ("head",)
    assert sum(x == ("fill",) for x in rows.values()) == 5 + 5  # 只練填空的，挑中的和最後一步的
    judged = {r["run"] for g in Fake.groups()["groups"].values() for r in g["runs"]}
    compared = {n for part in cmp.planned_revised().values() for n in part.values()}
    assert (len(judged), len(compared)) == (61, 194) and judged | compared <= set(rows)


@pytest.mark.parametrize("name", ACROSS)
def test_the_gates_find_equal_scores_that_only_b2_reads(fake, name):
    across(fake, name)
    fake.stops("一模一樣")


@pytest.mark.parametrize("name", ACROSS)
def test_b2_finds_equal_scores_that_only_the_gates_read(compare, name):
    compare.change.append(lambda f: across(f, name))
    with pytest.raises(SystemExit, match="一模一樣"):
        compare.run()
    assert not compare.out.exists()


@pytest.mark.parametrize("program", ["gates", "b2"])
def test_untaught_models_of_both_programs_may_be_equal(fake, compare, program):
    """``C`` 只有四關會讀，藏起一類的 ``tables-S1+score`` 只有 B2 會讀：合條件，兩邊都列出來。"""
    pair = LABELS3, f"{RETEST}/fuzzing-tables-S1+score-M-s3"
    if program == "gates":
        same_scores(fake, *pair)
        r, page = fake.judge()
    else:
        compare.change.append(lambda f: same_scores(f, *pair))
        r, page = compare.run()
    (row,) = r["same_scores"]
    assert (row["seed"], row["step"], row["runs"]) == (3, 10557, sorted(pair))
    assert row["different_parts"] == [] and same_table(page)[0][3:5] == ["全部", "沒有"]


# ---- 鎖定以後換了程式就停 ----

CHANGED = ["scripts/student_gates.py", "src/canfl/student/gates.py", "scripts/student_exam.py"]
CHANGED += ["scripts/student_teacher_compare.py", "scripts/student_table_teacher.py"]


@pytest.mark.parametrize("program", CHANGED)
def test_a_program_changed_after_the_lock_stops_both(fake, compare, program):
    want = f"鎖定以後程式換過：.*{re.escape(program)}"
    fake.lock["programs"][program] = compare.base.lock["programs"][program] = "x"
    fake.empty = compare.base.empty = True
    fake.stops(want)
    with pytest.raises(SystemExit, match=want):
        compare.run()
    assert not compare.out.exists()


def test_every_program_of_the_verdict_is_locked():
    """判定的兩支程式和它們匯入的學生模型程式都在清單裡（``student_why`` 只有別的判定會用）。"""
    others = {"student_why", "teacher_road_lit_eval"}
    found, todo = set(), ["student_gates", "student_teacher_compare"]
    while todo:
        name = todo.pop()
        path = SCRIPTS / f"{name}.py"
        if name in found | others or not path.is_file():
            continue
        found.add(name)
        tree = ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        todo += [a.name for n in tree if isinstance(n, ast.Import) for a in n.names]
    want = {f"scripts/{n}.py" for n in found}
    assert want <= set(exam.PROGRAMS) and "scripts/student_gates.py" in want
    assert set(exam.programs()) == set(exam.PROGRAMS)


def test_an_all_zero_standard_commit_is_refused(fake, compare, monkeypatch):
    monkeypatch.setitem(globals(), "COMMIT", "0" * 40)
    fake.empty = compare.base.empty = True
    fake.stops("不能全部是 0")
    with pytest.raises(SystemExit, match="不能全部是 0"):
        compare.run()


NOT_ALLOWED = {
    "種子不同": (MAIN1, "student-final-20261231/runs/T-S1+dense-M-s2", (10557, 10557)),
    "其中一個步數不同": (MAIN1, TABLES1, (10557, 10685)),
    "步數一樣但已經開始教": (MAIN1, TABLES1, (11709, 11709)),
    "main-dense": (
        "student-dense-20261229/runs/S1+dense-M-s3",
        "student-dense-20261229/runs/main-dense-M-s3",
        (10557, 10557),
    ),
    "分數頭的形式不同": (MAIN3, LABELS3, (10557, 10557)),
    "分數頭的形式不同，都是老師模型教": (MAIN3, OLD_TEACHING3, (10557, 10557)),
    "舊教法，種子不同": (OLD_TEACHING3, f"{RETEST}/tables-S1+score-M-s4", (10557, 10557)),
    "舊教法，步數不同": (OLD_TEACHING3, OLD_TABLES3, (10557, 10685)),
    "舊教法，有一個教特徵": (OLD_TEACHING3, f"{RETEST}/main-M-s3", (10557, 10557)),
}


@pytest.mark.parametrize("name", NOT_ALLOWED)
def test_any_other_equal_scores_still_stop(fake, name):
    same_scores(fake, *NOT_ALLOWED[name])
    fake.stops("一模一樣")


def test_the_untaught_exception_never_covers_masked_filling_only():
    """``S1`` 挑中的就是第 10,557 步，但它沒有分數頭，不在例外裡；教特徵的跟自己這一種也不行。"""
    row = {"group": "S1+dense", "checkpoint": "selected", "step": 10557, "seed": 0}
    assert exam.may_match(row, dict(row))
    for change in ({"group": "S1"}, {"checkpoint": "last"}, {"step": 10685}, {"seed": 1}):
        assert not exam.may_match(row, row | change)
    for group in ("S1", "main", "main-dense"):
        assert not exam.may_match(row | {"group": group}, row | {"group": group})


# ---- B1／B2 ----


class Compare:
    """B1／B2 的假分數。每一類的偵測率：老師模型的 0.6＋0.01×種子、兩張表的 0.4、只練填空 0.1。"""

    rates = {"S1+dense": 0.6, "T-S1+dense": 0.4, "S1+score": 0.3, "tables-S1+score": 0.5}
    rates |= {"main": 0.35, "main-dense": 0.45, "S1": 0.1, "two-tables": 0.2}

    def __init__(self, tmp_path, spare):
        self.base = Fake(tmp_path, spare)
        self.dir, self.out = tmp_path, tmp_path / "out"
        self.kinds = ["selected", "last", "two-tables", "old"]
        self.change = []  # 分數造好以後、寫檔以前

    def arrays(self, group, seed, family, jitter):
        up = 0.01 * (seed or 0) if group == "S1+dense" else 0
        rate = self.rates[group] + up
        test = np.where(LABEL == 0, 0.5, -1.0)
        for k, name in gates.CLASSES10.items():
            mine = family is None or name.removeprefix("masq_") == family
            where = np.flatnonzero(LABEL == k)
            test[where[: round((rate if mine else 1.0) * len(where))]] = 5  # 拿錯類別會變成 1
        normal = np.linspace(0, 1, 1321) + jitter
        out = {}
        for c in {"S1": ["fill"], "two-tables": ["head"]}.get(group, ["fill", "head"]):
            out[f"cal_a|{c}"] = out[f"cal_b|{c}"] = np.resize(normal[::2], 500)
            out[f"test|{c}"], first = test + jitter, 0
            for name, n in CLEAN_COUNTS.items():
                out[f"rec|{name}|{c}"] = np.r_[normal[first : first + n], np.full(EXTRA, 9.0)]
                first += n
        return out

    def run(self):
        self.base.files = {kind: {} for kind in KINDS}
        self.base.kinds = self.kinds
        known = exam.selected_models() | exam.reused_models()
        names = [n for part in cmp.planned_revised().values() for n in part.values()]
        for i, name in enumerate(names):
            m = known.get(name)
            who = (m.group, m.seed, m.family) if m else (name, None, None)
            self.base.files[Fake.kind_of(name)][name] = self.arrays(*who, i * 1e-6)
        for change in self.change:
            change(self.base)
        self.base.write()
        argv = ["--rules", "2.3-22", "--eval-dir", *(self.dir / k for k in self.kinds)]
        argv += ["--clean", self.dir / "clean.npz", "--standard-commit", COMMIT, "--out", self.out]
        argv += ["--model-lock", self.dir / "model-lock.json"] if self.base.with_lock else []
        cmp.main([str(a) for a in argv])
        page = (self.out / "README.md").read_text(encoding="utf-8")
        return json.loads((self.out / "result.json").read_text(encoding="utf-8")), page


@pytest.fixture
def compare(tmp_path, spare):
    folder = tmp_path / "b2"  # 有的測試同時用 ``fake``
    folder.mkdir()
    return Compare(folder, spare)


def test_planned_revised_is_the_registered_list():
    plan = cmp.planned_revised()
    sizes = {k: len(v) for k, v in plan.items()}
    assert sizes == {"judged": 30 + 30 + 5 + 1, "old": 90, "dense": 18, "seen": 20}
    names = [n for part in plan.values() for n in part.values()]
    assert len(names) == len(set(names))
    new = "student-final-20261231/runs"
    assert plan["judged"]["teacher", 2, "fuzzing"] == f"{new}/S1+dense-held-fuzzing-M-s2"
    assert plan["judged"]["tables", 2, "fuzzing"] == f"{new}/T-S1+dense-held-fuzzing-M-s2"
    assert plan["seen"]["T-S1+dense", 1, None] == f"{new}/T-S1+dense-M-s1"
    # 舊教法的 90 個就是 2.3-18 比的那 90 個
    assert plan["old"] == {k: v for k, v in cmp.planned().items() if k[2]}


def test_b2_is_judged_with_the_new_models_and_the_rest_is_only_listed(compare, capsys):
    r, page = compare.run()
    top = r["q_align"]
    want = [0.2 + 0.01 * s for s in SEEDS]
    assert top["over_tables"]["diffs"] == pytest.approx(want, abs=0.004)
    assert top["over_s1"]["diffs"] == pytest.approx([0.5 + 0.01 * s for s in SEEDS], abs=0.004)
    assert top["verdict"] == cmp.BETTER
    assert f"**B2 的判定（沒放進知識包的攻擊）：{cmp.BETTER}**" in page
    # 舊教法的兩張表比較好（0.5 對 0.3），但只列，不判
    old = r["old_teaching"]["q_align"]
    assert old["pairs"]["teacher-tables"]["metrics"]["tpr_at_fpr1"]["mean"] < -0.15
    assert old["note"] == "只列，不判" and "verdict" not in old
    assert '"verdict"' not in json.dumps([r["seen_attacks"], r["old_main_dense"], old])
    assert page.count("（只列，不判）") == 7 and "兩張表比較好**" not in page
    # percentile 只留數字和區間
    assert set(r["percentile"]) == {"note", "pairs"} and r["percentile"]["note"] == "只列，不判"
    assert '"verdict"' not in json.dumps(r["percentile"])
    assert "2,048 步" in page and len(r["reused_scores"]) == 15 and r["same_scores"] == []
    assert "## 沿用 12/19 分數的 15 個模型" in page and "從這次鎖定起才受保護" in page
    no_banned_words(page, json.dumps(r, ensure_ascii=False))
    # B1：10 類平均
    b1 = r["seen_attacks"]["q_align"]
    new = b1["每條訊息各一個分數（2.3-22）"]["diffs"]["tpr10_at_fpr1"]["diffs"]
    assert new == pytest.approx([20 + s for s in SEEDS], abs=0.4)
    before = b1["每窗一個分數（2.3-18 的舊教法）"]["diffs"]["tpr10_at_fpr1"]["mean"]
    assert before == pytest.approx(-20, abs=0.4)
    dense = r["old_main_dense"]["q_align"]["numbers"]["main-dense"]
    assert set(dense) == {"0", "1", "2"} and set(dense["0"]) == set(cmp.FAMILIES)
    assert cmp.SCOPE in page and cmp.S1_LIMIT in page
    assert "B2 的判定：" in capsys.readouterr().out
    widths = [x.count("|") for x in page.splitlines()]
    for a, b in zip(widths, widths[1:], strict=False):
        assert a == b or 0 in (a, b)


@pytest.mark.parametrize(
    ("change", "want"),
    [
        ({"T-S1+dense": 0.9}, cmp.WORSE),
        ({"T-S1+dense": 0.62}, cmp.UNCLEAR),
        ({"S1": 0.62}, cmp.ONLY_TABLES),
    ],
)
def test_b2_other_verdicts(compare, change, want):
    compare.rates = Compare.rates | change
    r, page = compare.run()
    assert r["q_align"]["verdict"] == want
    no_banned_words(page, json.dumps(r, ensure_ascii=False))
    if want == cmp.WORSE:
        words = "後續研究要不要改用兩張表當分數來源，另外討論和登記，不回頭換這次的主判版本。"
        assert words in page and "照實保留這次四項判定和 B2 的結果" in page


def test_b2_needs_the_last_checkpoints_for_the_duplicate_check(compare):
    compare.kinds = ["selected", "two-tables", "old"]
    with pytest.raises(SystemExit, match="要剛好是"):
        compare.run()
    assert not compare.out.exists()


def test_b2_refuses_a_swapped_teacher(compare):
    """紀錄寫的是兩張表教的，就不能當老師模型教的。"""
    run = "student-final-20261231/runs/S1+dense-held-fuzzing-M-s0"
    compare.base.results["selected"]["runs"][run]["score_source"] = "tables"
    with pytest.raises(SystemExit, match="score_source 是 tables，應該是 teacher"):
        compare.run()
    assert not compare.out.exists()


HELD = "student-final-20261231/runs/S1+dense-held-{}-M-s{}"
HELD_TABLES = "student-final-20261231/runs/T-S1+dense-held-{}-M-s{}"


def test_b2_accepts_equal_scores_of_the_old_teaching(compare):
    """舊教法藏起同一類：老師模型和兩張表教的，都挑到第 10,557 步。"""
    plan = cmp.planned_revised()["old"]
    a, b = (plan[g, 3, "fuzzing"] for g in (cmp.TEACHER, cmp.TABLES))
    compare.change.append(lambda f: same_scores(f, a, b))
    r, page = compare.run()
    (row,) = r["same_scores"]
    assert (row["seed"], row["step"], row["runs"]) == (3, 10557, sorted([a, b]))
    assert a in same_section(page) and b in same_section(page)


def test_b2_accepts_equal_scores_of_untaught_models(compare):
    a, b, c = HELD.format("fuzzing", 2), HELD_TABLES.format("fuzzing", 2), HELD.format(NAMED, 2)
    compare.change.append(lambda f: (same_scores(f, a, b), same_scores(f, a, c)))
    r, page = compare.run()
    (row,) = r["same_scores"]
    assert (row["seed"], row["step"], row["runs"]) == (2, 10557, sorted([a, b, c]))
    assert "還沒開始教分數的存檔" in page
    fuzzing = r["q_align"]["pairs"]["teacher-tables"]["families"]["fuzzing"]["tpr_at_fpr1"]
    assert fuzzing["diffs"][2] == 0 and fuzzing["diffs"][1] > 0.1


NAMED = "accelerator"


@pytest.mark.parametrize(
    ("a", "b", "steps"),
    [
        (HELD.format("fuzzing", 2), HELD_TABLES.format("fuzzing", 3), (10557, 10557)),
        (HELD.format("fuzzing", 2), HELD_TABLES.format("fuzzing", 2), (10557, 11709)),
        (
            HELD.format("fuzzing", 2),
            "student-rerun-20261219/loo/s-fuzzing-dense-s2",
            (10557, 10557),
        ),
    ],
)
def test_b2_stops_on_other_equal_scores(compare, a, b, steps):
    compare.change.append(lambda f: same_scores(f, a, b, steps))
    with pytest.raises(SystemExit, match="一模一樣"):
        compare.run()
    assert not compare.out.exists()


def step_42(fake):
    row = fake.results["selected"]["runs"][HELD.format("fuzzing", 0)]
    row |= {"step": 42, "selected_step": 42}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (without_lock, "要給 --model-lock"),
        (step_42, "的 (step|selected_step)"),
        (field("selected", script_sha256="x"), "一樣：script_sha256"),
        (lambda f: f.after_lock.append(lambda g: g.swap(*S1_FILES)), "sha256 不一樣"),
        (
            lambda f: f.after_lock.append(
                lambda g: g.swap(HELD.format("fuzzing", 0), HELD_TABLES.format("fuzzing", 0))
            ),
            "sha256 不一樣",
        ),
        (
            lambda f: f.after_lock.append(lambda g: g.swap(f"{MAIN0}@last", f"{MAIN1}@last")),
            "sha256 不一樣",
        ),
    ],
)
def test_b2_checks_the_lock_and_every_file(compare, change, match):
    compare.change.append(change)
    compare.base.empty = "sha256 不一樣" not in match  # 其他的在讀分數以前就停
    with pytest.raises(SystemExit, match=match):
        compare.run()
    assert not compare.out.exists()


S1_FILES = tuple(exam.mock.run_path("S1", s) for s in (0, 1))


def test_the_old_rules_refuse_the_new_option(tmp_path):
    argv = ["--clean", "x", "--standard-commit", COMMIT, "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="要跟 --rules 2.3-22 一起用"):
        cmp.main(["--eval-dir", "x", *argv, "--model-lock", "x"])
    argv += ["--groups", str(DOCS / "2.3-18-groups.json"), "--model-lock", "x"]
    argv += ["--student-changed", "no", "--teacher-reopened", "no"]
    with pytest.raises(SystemExit, match="要跟 2.3-22 的分組 JSON 一起用"):
        cli.main(["judge", "--eval-dir", "x", *argv])
