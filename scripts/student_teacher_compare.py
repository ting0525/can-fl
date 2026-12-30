"""需不需要老師模型（2.3-18「怎麼判」第二節）：沒放進知識包的攻擊，老師模型的分數教得比較好嗎？

比兩種 ``S1+score`` 學生模型，6 類攻擊輪流藏起來，種子 0～4：
只用老師模型的分數教（``C2-loo/<類>-S1+score-M-s*``），減 用兩張表的分數教
（``runs/<類>-tables-S1+score-M-s*``）。這個結果不影響四關。

每個模型用自己在 1,321 個攻擊開始前正常窗裡、第 14 高的分數當門檻，超過才算。先算被藏起來那一類的
偵測率（有注入也有偽裝的，兩種各算再平均），再把 6 類平均。同一個種子相減，得到 5 個差：
上限 < 0 是兩張表比較好；下限 > 0 是老師模型比較好，但還要再看它減「只練填空」的下限是不是也 > 0，
不是的話只能說「比兩張表好，但看不出有幫助」；其他是看不出差別。
判定用 ``q_align``，``percentile`` 並列。

只報不判：``main`` 留一類的數字和差，以及分數頭、填空兩個分數各自單獨用的偵測率。

    PYTHONPATH=src python scripts/student_teacher_compare.py \\
        --eval-dir <新的>/exam <新的>/exam-two-tables <12/19 的>/result \\
        --clean clean-windows.npz --standard-commit <40 碼> --out <新資料夾>

模型名單寫死在 ``planned``：60 個要比的、``main`` 留一類 30 個、``S1`` 種子 0～4、
``two-tables``。少一個就停。
12/19 的資料夾也有 ``C2-loo`` 的分數，但沒有整段錄製的，所以只會用新的那一份。

``--rules 2.3-22`` 是考前修訂以後的（2.3-22 第四節）：判的換成每條訊息各教一個分數的
``S1+dense-held-<類>`` 減 ``T-S1+dense-held-<類>``，判法、門檻、區間都不變。B1（看過的攻擊，
``S1+dense`` 減 ``T-S1+dense``）、舊教法的 B1／B2、舊的 ``main-dense`` 藏起一類都只列、不判。
``--eval-dir`` 要剛好給四個：挑中存檔的、最後一步的、兩張表自己的、12/19 的。最後一步的不算進任何
數字，只拿來一起查有沒有放錯的重複檔（跟四關同一個函式）。名單從 ``student_exam.py`` 來，
打分紀錄和沿用的分數檔要跟 ``--model-lock``（``student_exam.py lock`` 寫的）一樣::

    PYTHONPATH=src:scripts python scripts/student_teacher_compare.py --rules 2.3-22 \\
        --eval-dir <挑中存檔的> <最後一步的> <兩張表自己的> <12/19 的>/result \\
        --clean clean-windows.npz --model-lock <鎖定檔> --standard-commit <40 碼> --out <新資料夾>
"""

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import student_gates as sg
import student_rerun_jobs as jobs

from canfl.student import gates
from canfl.student.gates import CLEAN_COUNTS, SCALES, SEEDS, GateError

FAMILIES = jobs.FAMILIES
OLD, NEW = "student-fm-guided-20261129", "student-retest-20261228/runs"
TEACHER, TABLES, MAIN, S1, TWO_TABLES = "teacher", "tables", "main", "S1", "two-tables"
TITLES = {
    TEACHER: "老師模型的分數教",
    TABLES: "兩張表的分數教",
    MAIN: "`main`（分數加特徵）",
    S1: "只練填空",
    TWO_TABLES: "兩張表自己去考",
}
BETTER = "用分數教沒看過的攻擊，老師模型比兩張簡單的表好"
ONLY_TABLES = "比兩張表好，但看不出有幫助"
WORSE, UNCLEAR = "兩張表比較好", "看不出差別"
LIMIT = "而且只能說「當老師比較好」，不能說老師模型自己比兩張表好。"
MEANING = {  # 登記「怎麼判」第二節的話
    BETTER: f"兩個條件都成立，才能說「{BETTER}」。{LIMIT}",
    ONLY_TABLES: f"只成立第一個，要寫「{ONLY_TABLES}」。{LIMIT}",
    WORSE: "論文照實寫。要不要改用兩張表，由教授決定。",
    UNCLEAR: "論文要寫「不能說一定要用大模型」。",
}
REVISED_MEANING = MEANING | {  # 2.3-22：沒有教授簽名，這一種結果的處理改寫
    WORSE: "照實保留這次四項判定和 B2 的結果。後續研究要不要改用兩張表當分數來源，另外討論和登記，"
    "不回頭換這次的主判版本。"
}
REPORT_ONLY = "只報不判的數字，不能拿來推翻這個判定。"
PAIRS = {  # 名稱: (前, 後)，差＝前 減 後；前兩個用來判定
    "teacher-tables": (TEACHER, TABLES),
    "teacher-S1": (TEACHER, S1),
    "main-tables": (MAIN, TABLES),
    "main-teacher": (MAIN, TEACHER),
}
HELD_GROUPS = (TEACHER, TABLES, MAIN)  # 每個模型藏起一類
REVISED = "2.3-22"
JUDGED_PAIRS = {k: PAIRS[k] for k in ("teacher-tables", "teacher-S1")}  # 2.3-22 只有這兩個差
DENSE_HELD = "main-dense"  # 舊的藏起一類，只有 3 個種子
ALL_TITLES = TITLES | {DENSE_HELD: "`main-dense`（分數加特徵，每條訊息各一個）"}
# B1：看過的攻擊。名稱: (老師模型的分數教, 兩張表的分數教)
SEEN = {
    "每條訊息各一個分數（2.3-22）": ("S1+dense", "T-S1+dense"),
    "每窗一個分數（2.3-18 的舊教法）": ("S1+score", "tables-S1+score"),
}
SEEN_METRICS = {  # 10 類平均：(表頭, 倍數)
    "auroc10": ("AUROC", 1),
    "tpr10_at_fpr1": ("誤報 1% 的偵測率", 100),
    "tpr10_own": ("原本門檻的偵測率", 100),
    "fpr_own": ("原本門檻的誤報率（攻擊開始前）", 100),
}
ONLY_LISTED = "只列，不判"
# 2.3-22 第四節的話（測試會跟登記的原文比對）
SCOPE = (
    "結論只能說到「每條訊息各教一個分數的時候，老師模型當分數來源，比兩張表好／看不出差別／"
    "比較差」，不能拿來證明特徵有沒有用。"
)
S1_LIMIT = (
    "只練填空的 `S1` 挑存檔的時候看過全部類型（包括被藏起來的那一類），這對 `S1` 有利，"
    "所以「比只練填空好」這個條件是偏嚴的。"
)
S1_STEPS = (  # 2.3-18 要求揭露的限制
    "只練填空比用分數教的少練 2,048 步。所以第二個條件就算成立，也可能有一部分是多練的關係。"
)
COMPONENTS = {"head": "分數頭", "fill": "填空"}
METRICS = {  # 指標: (表頭, 是不是比例)
    "tpr_at_fpr1": ("誤報 1% 的偵測率", True),
    "auroc": ("AUROC（攻擊開始前的正常窗）", False),
    "auroc_test": ("AUROC（原本考卷的正常窗）", False),
    "tpr_own": ("原本門檻的偵測率", True),
    "fpr_own": ("原本門檻的誤報率（攻擊開始前）", True),
    "fpr_own_test": ("原本門檻的誤報率（原本考卷）", True),
}


def planned():
    """寫死的名單：{(組, 種子, 藏起來的類別): 模型}。"""
    out = {}
    for family in FAMILIES:
        for s in SEEDS:
            out[TEACHER, s, family] = f"{OLD}/C2-loo/{family}-S1+score-M-s{s}"
            out[TABLES, s, family] = f"{NEW}/{family}-tables-S1+score-M-s{s}"
            out[MAIN, s, family] = f"{OLD}/C2-loo/{family}-main-M-s{s}"
    for s in SEEDS:
        out[S1, s, None] = f"{OLD}/C1b/S1-M-s{s}" if s < 3 else f"{NEW}/S1-M-s{s}"
    out[TWO_TABLES, None, None] = TWO_TABLES
    return out


def classes_of(family):
    """這一類在考卷裡的標籤：有注入也有偽裝的是兩個，不然一個。"""
    return [n for n in gates.CLASSES10.values() if n.removeprefix("masq_") == family]


def verdict(over_tables, over_s1, meaning=MEANING):
    """兩組 5 個差：老師模型的分數教，減兩張表的分數教、減只練填空。"""
    first, second = gates.interval(over_tables), gates.interval(over_s1)
    if first["low"] > gates.TOL:
        name = BETTER if second["low"] > gates.TOL else ONLY_TABLES
    elif first["high"] < -gates.TOL:
        name = WORSE
    else:
        name = UNCLEAR
    return {
        "verdict": name,
        "meaning": f"{meaning[name]}{REPORT_ONLY}",
        "over_tables": first,
        "over_s1": second,
    }


def component_rates(test, label, clean, family):
    """分數頭、填空各自單獨用：{分數: 被藏起來那一類的偵測率}，門檻一樣是正常窗第 14 高。"""
    label_of = {n: k for k, n in gates.CLASSES10.items()}
    out = {}
    for comp in COMPONENTS:
        at = gates.fpr1_threshold(np.concatenate([x[comp] for x in clean.values()]))
        rates = [gates.alarm_rate(test[comp][label == label_of[n]], at) for n in classes_of(family)]
        out[comp] = float(np.mean(rates))
    return out


def model_numbers(cal_a, cal_b, test, label, clean, scale):
    """一個模型的 {類別: {指標: 數字}}；注入、偽裝先各算再平均。誤報率跟類別無關，每一類都一樣。"""
    row = gates.model_metrics(cal_a, cal_b, test, label, clean, scale)
    fused = gates.fuse(cal_a, test, scale)
    normal = fused[label == 0]
    label_of = {n: k for k, n in gates.CLASSES10.items()}
    auroc_test = {n: gates.auroc(normal, fused[label == k]) for n, k in label_of.items()}
    out = {}
    for family in FAMILIES:
        names = classes_of(family)
        per = [row["per_class"][n] for n in names]
        out[family] = {k: float(np.mean([x[k] for x in per])) for k in METRICS if k in per[0]}
        out[family]["auroc_test"] = float(np.mean([auroc_test[n] for n in names]))
        out[family]["fpr_own"] = row["fpr_own"]
        out[family]["fpr_own_test"] = gates.alarm_rate(normal, row["threshold_own"])
    return out


def pair_diffs(numbers, which=PAIRS):
    """``which`` 每一對，每個指標的 5 個差（6 類平均），和每一類各自的差。不判。"""
    for group in {g for pair in which.values() for g in pair}:
        for s in SEEDS:
            if set(numbers.get((group, s), {})) != set(FAMILIES):
                raise GateError(f"{TITLES[group]}、種子 {s}：沒有剛好 6 類")

    def diffs(a, b, key, families):
        return [
            float(np.mean([numbers[a, s][f][key] for f in families]))
            - float(np.mean([numbers[b, s][f][key] for f in families]))
            for s in SEEDS
        ]

    return {
        name: {
            "metrics": {k: gates.interval(diffs(a, b, k, FAMILIES)) for k in METRICS},
            "families": {
                f: {k: gates.interval(diffs(a, b, k, [f])) for k in METRICS} for f in FAMILIES
            },
        }
        for name, (a, b) in which.items()
    }


def compare(numbers, which=PAIRS, meaning=MEANING):
    """``numbers``：{(組, 種子): {類別: {指標: 數字}}} → 判定，和 ``which`` 每一對的差。"""
    pairs = pair_diffs(numbers, which)
    judged = [
        pairs[name]["metrics"]["tpr_at_fpr1"]["diffs"] for name in ("teacher-tables", "teacher-S1")
    ]
    return {**verdict(*judged, meaning), "pairs": pairs}


# ---- 讀檔 ----


def has_recordings(path):
    """分數檔有沒有 5 段整段錄製的分數（12/19 沒有替藏起一類的模型存）。"""
    with zipfile.ZipFile(path) as z:
        names = [n.removesuffix(".npy") for n in z.namelist()]
    return all(any(n.startswith(f"rec|{r}|") for n in names) for r in CLEAN_COUNTS)


def find(dirs, run):
    file = f"scores/{run.replace('/', '__')}.npz"
    found = [d for d in dirs if (d / file).is_file()]
    if not found:
        raise GateError(f"少了 {run}（看過 {[str(d) for d in dirs]}）")
    usable = [d for d in found if has_recordings(d / file)]
    if len(usable) != 1:
        raise GateError(f"{run}：有整段錄製分數的資料夾要剛好一個，找到 {len(usable)} 個")
    return usable[0]


def check_record(record, run, group, seed, family):
    """打分程式記的組別、種子、藏起來的類別，要跟名單一樣。"""
    row = {k.replace("/", "__"): v for k, v in record["runs"].items()}.get(run.replace("/", "__"))
    if record.get("smoke") is not False or row is None:
        raise GateError(f"{run}：打分紀錄裡沒有它，或不是正式打分")
    want = {"held_family": family, "seed": seed, "size": None if group == TWO_TABLES else "M"}
    want["group"] = {TEACHER: "S1+score", TABLES: "S1+score"}.get(group, group)
    for key, value in want.items():
        if key not in row or row[key] != value:
            raise GateError(f"{run}：打分紀錄的 {key} 是 {row.get(key)}，應該是 {value}")


def run(args):
    if not re.fullmatch(r"[0-9a-f]{40}", args.standard_commit):
        raise GateError("--standard-commit 要是完整的 40 碼提交編號（小寫）")
    if args.out.exists():
        raise GateError(f"{args.out} 已經存在，不覆蓋")
    dirs = args.eval_dir
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise GateError("--eval-dir 給了重複的資料夾")
    clean = sg.load_clean(args.clean)
    label, n_a, n_b = sg.load_test_labels(dirs[0] / "windows.npz")
    sg.check_same_windows(dirs)
    sizes = {"cal_a": n_a, "cal_b": n_b, "test": len(label)}
    sizes |= {f"rec|{n}": v["total"] for n, v in clean.items()}
    records = {d: sg.read_json(d / "result.json") for d in dirs}
    saved = sg.load_saved_sha(dirs)
    where = {key: find(dirs, name) for key, name in planned().items()}
    numbers, components = {scale: {} for scale in SCALES}, {}
    files, same = {}, {}
    for (group, seed, family), name in planned().items():
        folder = where[group, seed, family]
        check_record(records[folder], name, group, seed, family)
        scores = {S1: ("fill",), TWO_TABLES: ("head",)}.get(group, ("fill", "head"))
        path = folder / "scores" / f"{name.replace('/', '__')}.npz"
        cal_a, cal_b, test, normal, digest = sg.load_run(path, scores, sizes, clean)
        if digest in same:
            raise GateError(f"{name} 和 {same[digest]} 的分數一模一樣，是重複的檔")
        same[digest] = name
        files[name] = {"group": group, "seed": seed, "held_family": family, "sha256": sg.sha(path)}
        sg.check_saved_sha(saved, folder, name, files[name]["sha256"])
        if group in HELD_GROUPS:
            rates = component_rates(test, label, normal, family)
            components.setdefault(group, {}).setdefault(str(seed), {})[family] = rates
        for scale in SCALES:
            try:
                row = model_numbers(cal_a, cal_b, test, label, normal, scale)
            except GateError as e:
                raise GateError(f"{name}（{scale}）：{e}") from e
            # 藏起一類的模型只看被藏起來的那一類
            kept = {family: row[family]} if family else row
            numbers[scale].setdefault((group, seed), {}).update(kept)
    result = {
        "standard_commit": args.standard_commit,
        "verdict_scale": "q_align",
        **{scale: compare(numbers[scale]) for scale in SCALES},
        "numbers": {
            scale: {
                g: {str(s): row for (group, s), row in by_run.items() if group == g} for g in TITLES
            }
            for scale, by_run in numbers.items()
        },
        "components_tpr_at_fpr1": components,
        "report_only": ["main-tables", "main-teacher", "components_tpr_at_fpr1"],
        "runs": files,
        "checked_against_scores_json": sg.saved_sha_result(saved),
        "inputs_sha256": {
            "eval_windows": [sg.sha(d / "windows.npz") for d in dirs],
            "clean_windows": sg.sha(args.clean),
        },
        "code_sha256": {
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (__file__, sg.__file__, gates.__file__)
        },
        "numpy": np.__version__,
    }
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    page = readme(result)
    args.out.mkdir(parents=True)
    (args.out / "result.json").write_text(text, encoding="utf-8")
    (args.out / "README.md").write_text(page, encoding="utf-8")
    main_result = result["q_align"]
    print(f"判定：{main_result['verdict']}")
    print(f"減兩張表的分數教：{show_diff(main_result['over_tables'], True, 3)} 個百分點")
    print(f"減只練填空：{show_diff(main_result['over_s1'], True, 3)} 個百分點")
    print(main_result["meaning"])


# ---- 寫表格 ----


def show(value, is_rate):
    return f"{100 * value:.2f}%" if is_rate else f"{value:.4f}"


def show_diff(ci, is_rate, digits=2):
    return sg.ci_text(sg.pp(ci), digits) if is_rate else sg.ci_text(ci)


def readme(r):
    top = r["q_align"]
    out = [
        "# 需不需要老師模型：沒放進知識包的攻擊",
        "",
        f"標準檔的提交編號：`{r['standard_commit']}`。判定用 `q_align`；`percentile` 只並列。",
        "差都是同種子配對。區間＝5 個差的平均 ± 2.776 × 樣本標準差 ÷ √5。",
        "",
        f"**判定：{top['verdict']}**",
        "",
        top["meaning"],
        "",
        "判定看的兩個差（誤報 1% 的偵測率，6 類平均，百分點）：",
        "",
        *judged_table(top),
    ]
    for scale in SCALES:
        note = "判定用" if scale == r["verdict_scale"] else "並列，不影響判定"
        out += [f"## `{scale}`（{note}）", "", "6 類平均：", ""]
        out += held_tables(r["numbers"][scale], r[scale]["pairs"])
    out += component_table(r["components_tpr_at_fpr1"])
    out += sg.saved_sha_text(r["checked_against_scores_json"])
    return "\n".join([*out, *NOTES]) + "\n"


NOTES = (
    "表裡「差」的偵測率和誤報率是百分點，AUROC 不是。",
    "只練填空和兩張表沒有藏起任何一類，這裡是它們在這 6 類的數字。",
    "原本門檻的偵測率用的是原本考卷的攻擊窗，跟用哪一批正常窗無關，所以只有一欄。",
)


def held_tables(by_group, pairs, judged=True):
    """沒看過的攻擊：6 類平均、每一對的差、每一類。``judged=False``：全部只列，不判。"""
    out, rows = [], []
    for g, seeds in by_group.items():
        means = {
            s: {k: np.mean([row[f][k] for f in FAMILIES]) for k in METRICS}
            for s, row in seeds.items()
        }
        for s, m in means.items():
            cells = [show(m[k], rate) for k, (_, rate) in METRICS.items()]
            rows.append([ALL_TITLES[g], "沒有種子" if s == "None" else s, *cells])
        if len(means) > 1:
            cells = [
                show(np.mean([m[k] for m in means.values()]), rate)
                for k, (_, rate) in METRICS.items()
            ]
            rows.append([ALL_TITLES[g], "**平均**", *cells])
    for name, (a, b) in PAIRS.items():
        if name not in pairs:
            continue
        only = "" if name.startswith(TEACHER) else "，只報不判"
        only = only if judged else f"，{ONLY_LISTED}"
        metrics = pairs[name]["metrics"]
        diff = [show_diff(metrics[k], rate) for k, (_, rate) in METRICS.items()]
        rows.append([f"**{TITLES[a]} 減 {TITLES[b]}**", f"差 [區間]{only}", *diff])
    out += sg.table(["怎麼教", "種子", *(title for title, _ in METRICS.values())], rows)
    both = "teacher-tables" in pairs
    note = "；差是老師模型的分數教 減 兩張表的分數教" if both else ""
    out += [f"每一類（各種子平均{note}）：", ""]
    for key, (title, rate) in METRICS.items():
        if key.startswith("fpr"):
            continue
        rows = []
        for f in FAMILIES:
            cells = [
                show(np.mean([row[f][key] for row in seeds.values()]), rate)
                for seeds in by_group.values()
            ]
            if both:
                cells.append(show_diff(pairs["teacher-tables"]["families"][f][key], rate))
            rows.append([f"`{f}`", *cells])
        out += [f"{title}：", ""]
        head = ["藏起來的類別", *(ALL_TITLES[g] for g in by_group), *["差 [區間]"] * both]
        out += sg.table(head, rows)
    return out


def component_table(components):
    out = ["## 分數頭和填空分開看（只報不判）", ""]
    out += ["各自單獨用那一個分數，門檻一樣是正常窗第 14 高；6 類平均的偵測率。", ""]
    rows = []
    for g, seeds in components.items():
        means = {
            s: [np.mean([row[f][c] for f in FAMILIES]) for c in COMPONENTS]
            for s, row in seeds.items()
        }
        means["**平均**"] = np.mean(list(means.values()), axis=0)
        rows += [[TITLES[g], s, *(show(x, True) for x in m)] for s, m in means.items()]
    return out + sg.table(["怎麼教", "種子", *COMPONENTS.values()], rows)


# ---- 2.3-22 ----


def planned_revised():
    """2.3-22 的名單，分成四塊；每一塊是 {(組, 種子, 藏起來的類別): 模型}。

    ``judged`` 用來判；``old``（2.3-18 的舊教法）、``dense``（舊的 main-dense 藏起一類）、
    ``seen``（B1）只列。只練填空和兩張表自己去考，只在 ``judged`` 裡放一份。
    """
    import student_exam as exam  # 名單和核對；舊規則用不到

    held = {
        "S1+dense": TEACHER,
        "T-S1+dense": TABLES,
        "S1+score": TEACHER,
        "tables-S1+score": TABLES,
        "main": MAIN,
        "main-dense": DENSE_HELD,
    }
    out = {"judged": {}, "old": {}, "dense": {}, "seen": {}}
    for run, m in (exam.reused_models() | exam.selected_models()).items():
        if m.family:
            part = {"S1+dense": "judged", "T-S1+dense": "judged", "main-dense": "dense"}
            out[part.get(m.group, "old")][held[m.group], m.seed, m.family] = run
        elif m.group == "S1":
            out["judged"][S1, m.seed, None] = run
        elif any(m.group in pair for pair in SEEN.values()):
            out["seen"][m.group, m.seed, None] = run
    out["judged"][TWO_TABLES, None, None] = TWO_TABLES
    return out


def seen_diffs(rows):
    """B1：看過的攻擊，老師模型的分數教 減 兩張表的分數教。登記沒有寫怎樣算過，所以只列。

    ``rows``：{(組, 種子): ``gates.model_metrics`` 的結果}。
    """
    out = {}
    for title, (a, b) in SEEN.items():
        side = {g: {s: rows[g, s] for g2, s in rows if g2 == g} for g in (a, b)}
        out[title] = {
            "minus": [a, b],
            "note": ONLY_LISTED,
            "levels": {
                g: {str(s): {k: m[s][k] for k in SEEN_METRICS} for s in m} for g, m in side.items()
            },
            "diffs": {
                k: gates.interval(gates.paired(side[a], side[b], k, factor))
                for k, (_, factor) in SEEN_METRICS.items()
            },
        }
    return out


def run_revised(args):
    import student_exam as exam

    if not re.fullmatch(r"[0-9a-f]{40}", args.standard_commit):
        raise GateError("--standard-commit 要是完整的 40 碼提交編號（小寫）")
    if set(args.standard_commit) == {"0"}:
        raise GateError("--standard-commit 不能全部是 0")
    if args.out.exists():
        raise GateError(f"{args.out} 已經存在，不覆蓋")
    dirs = args.eval_dir
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise GateError("--eval-dir 給了重複的資料夾")
    clean = sg.load_clean(args.clean)
    label, n_a, n_b = sg.load_test_labels(dirs[0] / "windows.npz")
    sg.check_same_windows(dirs)
    need = (exam.SELECTED, exam.FINAL_STEP, exam.OLD, exam.TWO_TABLES)
    folders, exam_lock = exam.read_folders(dirs, need, args.model_lock)
    sizes = {"cal_a": n_a, "cal_b": n_b, "test": len(label)}
    sizes |= {f"rec|{n}": v["total"] for n, v in clean.items()}
    plan = planned_revised()
    numbers = {scale: {part: {} for part in plan if part != "seen"} for scale in SCALES}
    seen, components = {scale: {} for scale in SCALES}, {}
    twins, loaded = sg.check_all_scores(folders, exam_lock, sizes, clean)
    files = {}
    for part, rows in plan.items():
        for (group, seed, family), name in rows.items():
            files[name] = {"part": part, "group": group, "seed": seed, "held_family": family}
            files[name]["sha256"], given = loaded[name.replace("/", "__")]
            cal_a, cal_b, test, normal = given
            if part == "judged" and family:
                rates = component_rates(test, label, normal, family)
                components.setdefault(group, {}).setdefault(str(seed), {})[family] = rates
            for scale in SCALES:
                given = (cal_a, cal_b, test, label, normal, scale)
                try:
                    if part == "seen":
                        seen[scale][group, seed] = gates.model_metrics(*given)
                        continue
                    row = model_numbers(*given)
                except GateError as e:
                    raise GateError(f"{name}（{scale}）：{e}") from e
                kept = {family: row[family]} if family else row
                numbers[scale][part].setdefault((group, seed), {}).update(kept)

    def by_name(rows):
        groups = dict.fromkeys(g for g, _ in rows)
        return {g: {str(s): row for (g2, s), row in rows.items() if g2 == g} for g in groups}

    def with_s1(scale):
        """舊教法也要跟只練填空的比；它只在 ``judged`` 裡放一份。"""
        rows = numbers[scale]["judged"].items()
        return numbers[scale]["old"] | {k: row for k, row in rows if k[0] == S1}

    result = {
        "rules": REVISED,
        "standard_commit": args.standard_commit,
        "verdict_scale": "q_align",
        "scope": SCOPE,
        "limits": [S1_LIMIT, S1_STEPS],
        "q_align": compare(numbers["q_align"]["judged"], JUDGED_PAIRS, REVISED_MEANING),
        "percentile": {
            "note": ONLY_LISTED,
            "pairs": pair_diffs(numbers["percentile"]["judged"], JUDGED_PAIRS),
        },
        "numbers": {scale: by_name(numbers[scale]["judged"]) for scale in SCALES},
        "components_tpr_at_fpr1": components,
        "seen_attacks": {scale: seen_diffs(seen[scale]) for scale in SCALES},
        "old_teaching": {
            scale: {
                "note": ONLY_LISTED,
                "pairs": pair_diffs(with_s1(scale)),
                "numbers": by_name(numbers[scale]["old"]),
            }
            for scale in SCALES
        },
        "old_main_dense": {
            scale: {"note": ONLY_LISTED, "numbers": by_name(numbers[scale]["dense"])}
            for scale in SCALES
        },
        "report_only": [
            *("percentile", "seen_attacks", "old_teaching", "old_main_dense"),
            "components_tpr_at_fpr1",
        ],
        "runs": files,
        **sg.lock_result(exam_lock, args.model_lock),
        "same_scores": twins.listed(),
        "inputs_sha256": {
            "eval_windows": [sg.sha(d / "windows.npz") for d in dirs],
            "clean_windows": sg.sha(args.clean),
        },
        "code_sha256": {
            Path(f).name: sg.sha(f) for f in (__file__, sg.__file__, exam.__file__, gates.__file__)
        },
        "numpy": np.__version__,
    }
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    page = readme_revised(result)
    args.out.mkdir(parents=True)
    (args.out / "result.json").write_text(text, encoding="utf-8")
    (args.out / "README.md").write_text(page, encoding="utf-8")
    top = result["q_align"]
    print(f"B2 的判定：{top['verdict']}")
    print(f"減兩張表的分數教：{show_diff(top['over_tables'], True, 3)} 個百分點")
    print(f"減只練填空：{show_diff(top['over_s1'], True, 3)} 個百分點")
    print(f"{top['meaning']}\n{SCOPE}")


def seen_tables(found):
    """B1 的表，兩種教法各一張。"""
    out = []
    for title, x in found.items():
        rows = []
        for g, seeds in x["levels"].items():
            rows += [
                [f"`{g}`", s, *(seen_cell(m, k) for k in SEEN_METRICS)] for s, m in seeds.items()
            ]
            mean = {k: np.mean([m[k] for m in seeds.values()]) for k in SEEN_METRICS}
            rows.append([f"`{g}`", "**平均**", *(seen_cell(mean, k) for k in SEEN_METRICS)])
        a, b = x["minus"]
        diffs = [
            sg.ci_text(x["diffs"][k], 4 if f == 1 else 2) for k, (_, f) in SEEN_METRICS.items()
        ]
        rows.append([f"**`{a}` 減 `{b}`**", f"差 [區間]，{ONLY_LISTED}", *diffs])
        out += [f"{title}：", ""]
        out += sg.table(["怎麼教", "種子", *(t for t, _ in SEEN_METRICS.values())], rows)
    return out


def seen_cell(m, key):
    return show(m[key], SEEN_METRICS[key][1] == 100)


def readme_revised(r):
    top = r["q_align"]
    out = [
        "# 需不需要老師模型（2.3-22 第四節，每條訊息各教一個分數）",
        "",
        f"標準檔的提交編號：`{r['standard_commit']}`。判定用 `q_align`；`percentile` 只並列。",
        "差都是同種子配對。區間＝5 個差的平均 ± 2.776 × 樣本標準差 ÷ √5。這個結果不影響四關。",
        "",
        f"**B2 的判定（沒放進知識包的攻擊）：{top['verdict']}**",
        "",
        top["meaning"],
        "",
        r["scope"],
        "",
        *(line for x in r["limits"] for line in (x, "")),
        "判定看的兩個差（誤報 1% 的偵測率，6 類平均，百分點）：",
        "",
        *judged_table(top),
    ]
    for scale in SCALES:
        judged = scale == r["verdict_scale"]
        out += [f"## B2，`{scale}`（{'判定用' if judged else ONLY_LISTED}）", "", "6 類平均：", ""]
        out += held_tables(r["numbers"][scale], r[scale]["pairs"], judged=judged)
    out += component_table(r["components_tpr_at_fpr1"])
    for scale in SCALES:
        out += [f"## B1：看過的攻擊，10 類平均，`{scale}`（{ONLY_LISTED}）", ""]
        out += ["登記沒有寫 B1 怎樣算過，所以只列差和區間。AUROC 以外的差是百分點。", ""]
        out += seen_tables(r["seen_attacks"][scale])
    for scale in SCALES:
        x = r["old_teaching"][scale]
        out += [f"## 舊教法的 B2（2.3-18，每窗一個分數），`{scale}`（{ONLY_LISTED}）", ""]
        out += held_tables(x["numbers"], x["pairs"], judged=False)
    for scale in SCALES:
        out += [f"## 舊的 `main-dense` 藏起一類，`{scale}`（{ONLY_LISTED}）", ""]
        out += ["只有 3 個種子，在另一種顯示卡（RTX 2080 Ti）上練的，不算區間。", ""]
        out += held_tables(r["old_main_dense"][scale]["numbers"], {}, judged=False)
    out += sg.same_scores_section(r["same_scores"])
    out += sg.reused_section(r["reused_scores"].items())
    out += sg.checked_text(r)
    return "\n".join([*out, *NOTES]) + "\n"


def judged_table(top):
    """判定看的兩個差。"""
    return sg.table(
        ["條件", "差 [區間]", "區間下限 > 0"],
        [
            [
                f"{TITLES[TEACHER]} 減 {TITLES[other]}",
                show_diff(top[key], True, 3),
                "是" if top[key]["low"] > gates.TOL else "否",
            ]
            for key, other in (("over_tables", TABLES), ("over_s1", S1))
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval-dir", type=Path, nargs="+", required=True, help="打分資料夾")
    parser.add_argument("--clean", type=Path, required=True, help="student_gates.py windows 的輸出")
    parser.add_argument("--standard-commit", required=True, help="標準檔的提交編號（40 碼）")
    parser.add_argument("--out", type=Path, required=True, help="輸出資料夾，不能已經存在")
    parser.add_argument("--rules", choices=("2.3-18", REVISED), default="2.3-18")
    parser.add_argument(
        "--model-lock", type=Path, help="2.3-22 一定要給：student_exam.py lock 寫的鎖定檔"
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.model_lock and args.rules != REVISED:
        raise SystemExit(f"停止：--model-lock 要跟 --rules {REVISED} 一起用")
    try:
        (run_revised if args.rules == REVISED else run)(args)
    except GateError as e:
        raise SystemExit(f"停止：{e}") from e


if __name__ == "__main__":
    main()
