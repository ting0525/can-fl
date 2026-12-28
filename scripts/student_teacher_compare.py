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
REPORT_ONLY = "只報不判的數字，不能拿來推翻這個判定。"
PAIRS = {  # 名稱: (前, 後)，差＝前 減 後；前兩個用來判定
    "teacher-tables": (TEACHER, TABLES),
    "teacher-S1": (TEACHER, S1),
    "main-tables": (MAIN, TABLES),
    "main-teacher": (MAIN, TEACHER),
}
HELD_GROUPS = (TEACHER, TABLES, MAIN)  # 每個模型藏起一類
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


def verdict(over_tables, over_s1):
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
        "meaning": f"{MEANING[name]}{REPORT_ONLY}",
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


def compare(numbers):
    """``numbers``：{(組, 種子): {類別: {指標: 數字}}} → 判定，和 ``PAIRS`` 每一對的差。

    每一對有每個指標的 5 個差（6 類平均），和每一類各自的差。
    """
    for group in {g for pair in PAIRS.values() for g in pair}:
        for s in SEEDS:
            if set(numbers.get((group, s), {})) != set(FAMILIES):
                raise GateError(f"{TITLES[group]}、種子 {s}：沒有剛好 6 類")

    def diffs(a, b, key, families):
        return [
            float(np.mean([numbers[a, s][f][key] for f in families]))
            - float(np.mean([numbers[b, s][f][key] for f in families]))
            for s in SEEDS
        ]

    pairs = {
        name: {
            "metrics": {k: gates.interval(diffs(a, b, k, FAMILIES)) for k in METRICS},
            "families": {
                f: {k: gates.interval(diffs(a, b, k, [f])) for k in METRICS} for f in FAMILIES
            },
        }
        for name, (a, b) in PAIRS.items()
    }
    judged = [
        pairs[name]["metrics"]["tpr_at_fpr1"]["diffs"] for name in ("teacher-tables", "teacher-S1")
    ]
    return {**verdict(*judged), "pairs": pairs}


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
        *sg.table(
            ["條件", "差 [區間]", "區間下限 > 0"],
            [
                [
                    f"{TITLES[TEACHER]} 減 {TITLES[other]}",
                    show_diff(top[key], True, 3),
                    "是" if top[key]["low"] > gates.TOL else "否",
                ]
                for key, other in (("over_tables", TABLES), ("over_s1", S1))
            ],
        ),
    ]
    for scale in SCALES:
        note = "判定用" if scale == r["verdict_scale"] else "並列，不影響判定"
        by_group, found = r["numbers"][scale], r[scale]
        out += [f"## `{scale}`（{note}）", "", "6 類平均：", ""]
        rows = []
        for g, seeds in by_group.items():
            means = {
                s: {k: np.mean([row[f][k] for f in FAMILIES]) for k in METRICS}
                for s, row in seeds.items()
            }
            for s, m in means.items():
                cells = [show(m[k], rate) for k, (_, rate) in METRICS.items()]
                rows.append([TITLES[g], "沒有種子" if s == "None" else s, *cells])
            if len(means) > 1:
                cells = [
                    show(np.mean([m[k] for m in means.values()]), rate)
                    for k, (_, rate) in METRICS.items()
                ]
                rows.append([TITLES[g], "**平均**", *cells])
        for name, (a, b) in PAIRS.items():
            only = "" if name.startswith(TEACHER) else "，只報不判"
            metrics = found["pairs"][name]["metrics"]
            diff = [show_diff(metrics[k], rate) for k, (_, rate) in METRICS.items()]
            rows.append([f"**{TITLES[a]} 減 {TITLES[b]}**", f"差 [區間]{only}", *diff])
        out += sg.table(["怎麼教", "種子", *(title for title, _ in METRICS.values())], rows)
        out += ["每一類（各種子平均；差是老師模型的分數教 減 兩張表的分數教）：", ""]
        for key, (title, rate) in METRICS.items():
            if key.startswith("fpr"):
                continue
            rows = []
            for f in FAMILIES:
                cells = [
                    show(np.mean([row[f][key] for row in seeds.values()]), rate)
                    for seeds in by_group.values()
                ]
                rows.append(
                    [
                        f"`{f}`",
                        *cells,
                        show_diff(found["pairs"]["teacher-tables"]["families"][f][key], rate),
                    ]
                )
            out += [f"{title}：", ""]
            out += sg.table(["藏起來的類別", *(TITLES[g] for g in by_group), "差 [區間]"], rows)
    out += ["## 分數頭和填空分開看（只報不判）", ""]
    out += ["各自單獨用那一個分數，門檻一樣是正常窗第 14 高；6 類平均的偵測率。", ""]
    rows = []
    for g, seeds in r["components_tpr_at_fpr1"].items():
        means = {
            s: [np.mean([row[f][c] for f in FAMILIES]) for c in COMPONENTS]
            for s, row in seeds.items()
        }
        means["**平均**"] = np.mean(list(means.values()), axis=0)
        rows += [[TITLES[g], s, *(show(x, True) for x in m)] for s, m in means.items()]
    out += sg.table(["怎麼教", "種子", *COMPONENTS.values()], rows)
    out += sg.saved_sha_text(r["checked_against_scores_json"])
    out += [
        "表裡「差」的偵測率和誤報率是百分點，AUROC 不是。",
        "只練填空和兩張表沒有藏起任何一類，這裡是它們在這 6 類的數字。",
        "原本門檻的偵測率用的是原本考卷的攻擊窗，跟用哪一批正常窗無關，所以只有一欄。",
    ]
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval-dir", type=Path, nargs="+", required=True, help="打分資料夾")
    parser.add_argument("--clean", type=Path, required=True, help="student_gates.py windows 的輸出")
    parser.add_argument("--standard-commit", required=True, help="標準檔的提交編號（40 碼）")
    parser.add_argument("--out", type=Path, required=True, help="輸出資料夾，不能已經存在")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        run(args)
    except GateError as e:
        raise SystemExit(f"停止：{e}") from e


if __name__ == "__main__":
    main()
