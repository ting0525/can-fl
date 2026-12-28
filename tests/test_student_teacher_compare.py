"""「需不需要老師模型」比較程式的測試。全部用自己造的假分數，只需要 numpy 和 pytest。"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from canfl.student import gates
from canfl.student.gates import CLEAN_COUNTS, SEEDS, GateError

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmp = load_script("student_teacher_compare")
FAMILIES = cmp.FAMILIES


# ---- 判定 ----


def shifted(low=None, high=None):
    """5 個差，讓區間下限（或上限）剛好在指定的位置。"""
    d = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    half = 2.776 * d.std(ddof=1) / 5**0.5
    return d + (low + half if high is None else high - half)


BOTH = "用分數教沒看過的攻擊，老師模型比兩張簡單的表好"
FIRST_ONLY = "比兩張表好，但看不出有幫助"
UP, DOWN = [0.10, 0.12, 0.08, 0.10, 0.10], [-0.10, -0.12, -0.08, -0.10, -0.10]
MIXED = [0.10, -0.12, 0.08, -0.10, 0.10]


@pytest.mark.parametrize(
    ("over_tables", "over_s1", "want"),
    [
        (UP, UP, BOTH),
        (UP, MIXED, FIRST_ONLY),
        (UP, DOWN, FIRST_ONLY),
        (UP, shifted(low=0.0), FIRST_ONLY),  # 下限剛好 0：要大於 0
        (UP, shifted(low=1e-6), BOTH),
        (shifted(low=1e-6), UP, BOTH),
        (shifted(low=0.0), UP, "看不出差別"),
        (MIXED, UP, "看不出差別"),
        ([0.0] * 5, UP, "看不出差別"),
        (shifted(high=0.0), UP, "看不出差別"),
        (shifted(high=-1e-6), UP, "兩張表比較好"),
        (DOWN, UP, "兩張表比較好"),
        (DOWN, DOWN, "兩張表比較好"),
    ],
)
def test_verdict(over_tables, over_s1, want):
    found = cmp.verdict(over_tables, over_s1)
    assert found["verdict"] == want
    assert found["meaning"].endswith("只報不判的數字，不能拿來推翻這個判定。")


def test_the_words_are_those_of_the_registration():
    text = (SCRIPTS.parent / "docs/steps/2.3-18-student-retest.md").read_text(encoding="utf-8")
    for words in (
        *(BOTH, FIRST_ONLY, "不能說一定要用大模型"),
        *("論文照實寫。要不要改用兩張表，由教授決定", "不能說老師模型自己比兩張表好"),
        *("只報不判的數字，不能拿來推翻這個判定。", "兩張表比較好", "看不出差別"),
    ):
        assert words in text and any(
            words in x for x in (*cmp.MEANING.values(), *cmp.MEANING, cmp.REPORT_ONLY)
        )


def test_planned_models_are_the_registered_ones():
    """每個模型都在登記的考試名單或四關的分組裡，沒有少也沒有重複。"""
    plan = cmp.planned()
    assert len(plan) == len(set(plan.values())) == 30 + 30 + 30 + 5 + 1
    docs = SCRIPTS.parent / "docs/steps"
    exam = (docs / "2.3-18-exam-models.txt").read_text(encoding="utf-8").split()
    assert {v for k, v in plan.items() if k[2]} <= set(exam)
    groups = json.loads((docs / "2.3-18-groups.json").read_text(encoding="utf-8"))["groups"]
    s1 = {r["seed"]: r["run"] for r in groups["S1"]["runs"]}
    assert {k[1]: v for k, v in plan.items() if k[0] == "S1"} == s1


def test_classes_of_each_family():
    assert cmp.classes_of("fuzzing") == ["fuzzing"]
    assert cmp.classes_of("accelerator") == ["accelerator"]
    assert cmp.classes_of("max_speedometer") == ["max_speedometer", "masq_max_speedometer"]
    assert sum(len(cmp.classes_of(f)) for f in FAMILIES) == 10


# ---- 從頭到尾 ----

SIZES = dict.fromkeys(range(1, 13), 200) | {0: 1000, 2: 43, 9: 43, 6: 254, 7: 150}
LABEL = np.repeat(list(SIZES), list(SIZES.values()))
EXTRA = 3


def scores(rates, comps, jitter):
    """假的分數檔。正常窗在 0～1，抓到的攻擊窗是 5，沒抓到的是 −1；``rates``：{標籤: 偵測率}。"""
    test = np.where(LABEL == 0, 0.5, -1.0)
    for k, rate in rates.items():
        where = np.flatnonzero(LABEL == k)
        test[where[: round(rate * len(where))]] = 5
    normal = np.linspace(0, 1, 1321) + jitter  # 讓每個模型的分數檔都不一樣
    out = {}
    for c in comps:
        out[f"cal_a|{c}"] = out[f"cal_b|{c}"] = normal[::2]
        out[f"test|{c}"] = test + jitter
        first = 0
        for name, n in CLEAN_COUNTS.items():
            out[f"rec|{name}|{c}"] = np.r_[normal[first : first + n], np.full(EXTRA, 9.0)]
            first += n
    return out


def rates_for(family, injected, masked, others):
    names = {n: k for k, n in gates.ATTACKS.items()}
    out = {k: others for k in gates.CLASSES10}
    out[names[family]] = injected
    if f"masq_{family}" in names:
        out[names[f"masq_{family}"]] = masked
    return out


class Fake:
    """老師模型教的，種子 s 每一類：注入 0.60 + 0.02s、偽裝 0.40 + 0.02s。

    兩張表教的，注入 0.40、偽裝 0.20；main 注入 0.50、偽裝 0.30；只練填空每一類都是 0.10。
    老師模型教的只有分數頭抓得到，它的填空一個都抓不到；其他的兩個分數一樣。
    有兩種的 4 類平均 0.50 + 0.02s，只有注入的 2 類 0.60 + 0.02s。
    """

    def __init__(self, tmp_path):
        self.dir, self.out = tmp_path, tmp_path / "out"
        self.files, self.info = {}, {}
        self.saved = lambda saved: None  # 改 ``saved_folder`` 的 scores.json 內容
        self.saved_folder = "exam"
        for i, ((group, seed, family), run) in enumerate(cmp.planned().items()):
            self.info[run] = {"seed": seed, "held_family": family, "size": "M"}
            taught = {"teacher": "S1+score", "tables": "S1+score"}
            self.info[run]["group"] = taught.get(group, group)
            up = {"teacher": 0.2 + 0.02 * (seed or 0), "main": 0.1}.get(group, 0)
            if family:  # 其他類別都抓得到：如果用錯類別，數字會變成 1
                rates = rates_for(family, 0.4 + up, 0.2 + up, 1.0)
            else:
                rates = dict.fromkeys(gates.CLASSES10, 0.1)
            comps = {"S1": ["fill"], "two-tables": ["head"]}.get(group, ["fill", "head"])
            self.files[run] = scores(rates, comps, i * 1e-6)
            if group == "teacher":
                missed = np.where(LABEL == 0, 0.5, -1.0) + i * 1e-6
                self.files[run]["test|fill"] = missed
        self.info["two-tables"]["size"] = None

    def folder_of(self, run):
        if run == "two-tables":
            return "exam-two-tables"
        return "old" if "/C1b/" in run else "exam"

    def run(self):
        windows = {"test_uid": np.arange(3090), "test_label": LABEL, "dev_uid": np.array([9999])}
        windows |= {k: np.full(661, "a") for k in ("cal_a_recording", "cal_b_recording")}
        clean = {"window": np.array(128), "margin_s": np.array(1.0)}
        for name, n in CLEAN_COUNTS.items():
            clean |= {f"{name}|index": np.arange(n), f"{name}|start": np.array(30.0)}
            clean |= {f"{name}|count": np.array(n), f"{name}|total": np.array(n + EXTRA)}
        np.savez(self.dir / "clean.npz", **clean)
        dirs = [self.dir / d for d in ("exam", "exam-two-tables", "old")]
        for d in dirs:
            (d / "scores").mkdir(parents=True)
            np.savez(d / "windows.npz", **windows)
            runs = {r: v for r, v in self.info.items() if self.folder_of(r) == d.name}
            text = json.dumps({"smoke": False, "runs": runs})
            (d / "result.json").write_text(text, encoding="utf-8")
        for run, z in self.files.items():
            file = f"{run.replace('/', '__')}.npz"
            np.savez(self.dir / self.folder_of(run) / "scores" / file, **z)
            if "/C2-loo/" in run:  # 12/19 也有這些模型的分數，但沒有整段錄製的
                old = {k: v for k, v in z.items() if not k.startswith("rec|")}
                np.savez(self.dir / "old" / "scores" / file, **old)
        for d in dirs[:2]:  # 12/19 的資料夾沒有 scores.json
            saved = {
                r: cmp.sg.sha(d / "scores" / f"{r.replace('/', '__')}.npz")
                for r in self.files
                if self.folder_of(r) == d.name
            }
            if d.name == self.saved_folder:
                self.saved(saved)
            (d / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
        argv = ["--eval-dir", *dirs, "--clean", self.dir / "clean.npz"]
        cmp.main([str(a) for a in [*argv, "--standard-commit", COMMIT, "--out", self.out]])
        return json.loads((self.out / "result.json").read_text(encoding="utf-8"))

    def stops(self, match):
        with pytest.raises(SystemExit, match=match):
            self.run()
        assert not self.out.exists()


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def test_end_to_end_by_hand(fake, capsys):
    r = fake.run()
    top = r["q_align"]
    # 每一類的差都是 0.20 + 0.02 × 種子；6 類平均也是。254 窗、150 窗四捨五入最多差 0.002
    want = [0.20, 0.22, 0.24, 0.26, 0.28]
    assert top["over_tables"]["diffs"] == pytest.approx(want, abs=0.001)
    assert top["over_tables"]["mean"] == pytest.approx(0.24, abs=0.001)
    half = 2.776 * (0.001) ** 0.5 / 5**0.5  # 差的樣本變異數是 0.004 / 4 = 0.001
    assert top["over_tables"]["low"] == pytest.approx(0.24 - half, abs=0.001)
    assert top["verdict"] == BOTH
    # 只練填空每一類 0.10；老師模型教的 6 類平均是 (4 × 0.50 + 2 × 0.60) / 6 + 0.02 × 種子
    want = [3.2 / 6 - 0.10 + 0.02 * s for s in SEEDS]
    assert top["over_s1"]["diffs"] == pytest.approx(want, abs=0.001)
    pairs = {k: v["metrics"]["tpr_at_fpr1"] for k, v in top["pairs"].items()}
    assert pairs["teacher-tables"] == top["over_tables"] and pairs["teacher-S1"] == top["over_s1"]
    assert pairs["main-tables"]["diffs"] == pytest.approx([0.10] * 5, abs=0.001)
    want = [-0.10 - 0.02 * s for s in SEEDS]
    assert pairs["main-teacher"]["diffs"] == pytest.approx(want, abs=0.001)
    fuzzing = top["pairs"]["main-tables"]["families"]["fuzzing"]["tpr_at_fpr1"]
    assert fuzzing["mean"] == pytest.approx((127 - 102) / 254)
    parts = r["components_tpr_at_fpr1"]
    assert list(parts) == ["teacher", "tables", "main"]
    assert parts["teacher"]["1"]["max_speedometer"] == pytest.approx({"head": 0.52, "fill": 0})
    assert parts["tables"]["1"]["max_speedometer"] == pytest.approx({"head": 0.3, "fill": 0.3})
    assert parts["main"]["4"]["max_speedometer"] == pytest.approx({"head": 0.4, "fill": 0.4})
    numbers = r["numbers"]["q_align"]
    row = numbers["teacher"]["1"]["max_speedometer"]
    assert row["tpr_at_fpr1"] == pytest.approx((0.62 + 0.42) / 2)  # 注入、偽裝各算再平均
    assert row["auroc"] == pytest.approx(0.52)  # 抓到的贏過全部正常窗，沒抓到的輸給全部
    assert row["auroc_test"] == pytest.approx(0.52)
    assert row["tpr_own"] == pytest.approx(0.52)
    assert row["fpr_own"] == pytest.approx(0.01, abs=0.001)
    assert row["fpr_own_test"] == 0
    assert numbers["tables"]["1"]["fuzzing"]["tpr_at_fpr1"] == pytest.approx(102 / 254)
    assert set(numbers["S1"]) == set("01234") and set(numbers["two-tables"]) == {"None"}
    assert numbers["S1"]["3"]["accelerator"]["tpr_at_fpr1"] == pytest.approx(0.1)
    assert set(r["percentile"]) == set(top)
    checked = {Path(d).name: ok for d, ok in r["checked_against_scores_json"].items()}
    assert checked == {"exam": True, "exam-two-tables": True, "old": False}
    assert all("C2-loo" not in n or v["group"] in ("teacher", "main") for n, v in r["runs"].items())
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert f"**判定：{BOTH}**" in page and COMMIT in page
    assert "只報不判的數字，不能拿來推翻這個判定。" in page
    assert page.count("沒有 sha256 紀錄可以核對") == 1
    # 分開看的那張表：老師模型教的，分數頭平均 0.5333 + 0.04，填空 0
    row = next(x for x in page.split("## 分數頭")[1].splitlines() if "**平均**" in x)
    assert row.startswith("| 老師模型的分數教 | **平均** | 57.") and row.endswith("| 0.00% |")
    widths = [line.count("|") for line in page.splitlines()]
    for a, b in zip(widths, widths[1:], strict=False):
        assert a == b or 0 in (a, b)
    printed = capsys.readouterr().out
    assert f"判定：{BOTH}" in printed and "不能拿來推翻這個判定" in printed
    with pytest.raises(SystemExit, match="不覆蓋"):
        cmp.main(
            ["--eval-dir", "x", "--clean", "x", "--standard-commit", COMMIT]
            + ["--out", str(fake.out)]
        )


def swap(fake):
    """老師模型教的和兩張表教的分數對調。"""
    plan = cmp.planned()
    for f in FAMILIES:
        for s in SEEDS:
            a, b = plan["teacher", s, f], plan["tables", s, f]
            fake.files[a], fake.files[b] = fake.files[b], fake.files[a]


def test_tables_better_and_no_difference(fake):
    swap(fake)
    r = fake.run()
    assert r["q_align"]["verdict"] == "兩張表比較好"
    assert "由教授決定" in (fake.out / "README.md").read_text(encoding="utf-8")


def test_no_difference_when_seeds_disagree(fake):
    plan = cmp.planned()
    for f in FAMILIES:
        for s in (0, 1):  # 兩個種子反過來
            a, b = plan["teacher", s, f], plan["tables", s, f]
            fake.files[a], fake.files[b] = fake.files[b], fake.files[a]
    r = fake.run()
    assert r["q_align"]["verdict"] == "看不出差別"
    assert "不能說一定要用大模型" in (fake.out / "README.md").read_text(encoding="utf-8")


def test_better_than_the_tables_but_not_than_filling_only(fake):
    """第二個條件不成立：只練填空每一類都是 0.55，跟老師模型教的（0.53～0.61）分不出來。"""
    for i, s in enumerate(SEEDS):
        rates = dict.fromkeys(gates.CLASSES10, 0.55)
        fake.files[cmp.planned()["S1", s, None]] = scores(rates, ["fill"], 0.001 + i * 1e-6)
    r = fake.run()
    top = r["q_align"]
    assert top["over_tables"]["low"] > 0 > top["over_s1"]["low"]
    assert top["verdict"] == FIRST_ONLY
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert f"**判定：{FIRST_ONLY}**" in page and BOTH not in page


@pytest.mark.parametrize(
    "key", [("teacher", 2, "fuzzing"), ("tables", 4, "accelerator"), ("main", 3, "fuzzing")]
)
def test_stops_when_a_model_is_missing(fake, key):
    run = cmp.planned()[key]
    del fake.files[run]
    fake.stops("少了")


def test_stops_when_only_the_old_scores_without_recordings_exist(fake):
    run = cmp.planned()["teacher", 0, "fuzzing"]
    fake.files[run] = {k: v for k, v in fake.files[run].items() if not k.startswith("rec|")}
    fake.stops("找到 0 個")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"held_family": "accelerator"}, "held_family 是 accelerator，應該是 fuzzing"),
        ({"held_family": None}, "held_family 是 None"),
        ({"seed": 1}, "seed 是 1"),
        ({"group": "main"}, "group 是 main"),
    ],
)
def test_stops_when_the_record_disagrees(fake, change, match):
    fake.info[cmp.planned()["tables", 0, "fuzzing"]] |= change
    fake.stops(match)


def test_stops_on_nan(fake):
    fake.files[cmp.planned()["S1", 3, None]]["test|fill"][5] = np.nan
    fake.stops("NaN")


def test_compare_needs_all_six_families():
    row = {f: dict.fromkeys(cmp.METRICS, 0.5) for f in FAMILIES}
    numbers = {(g, s): dict(row) for g in ("teacher", "tables", "main", "S1") for s in SEEDS}
    assert cmp.compare(numbers)["verdict"] == "看不出差別"
    del numbers["tables", 3]["fuzzing"]
    with pytest.raises(GateError, match="6 類"):
        cmp.compare(numbers)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda saved, run: saved.update({run: "0" * 64}), "sha256 不一樣"),
        (lambda saved, run: saved.pop(run), "沒有記錄"),
    ],
)
def test_stops_when_a_score_file_is_not_the_recorded_one(fake, change, match):
    fake.saved = lambda saved: change(saved, cmp.planned()["main", 2, "fuzzing"])
    fake.stops(match)


def test_stops_when_the_scores_of_the_tables_changed(fake):
    fake.saved_folder = "exam-two-tables"
    fake.saved = lambda saved: saved.update({"two-tables": "0" * 64})
    fake.stops("two-tables：跟 scores.json 記的 sha256 不一樣")
