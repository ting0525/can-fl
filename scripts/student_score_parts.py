"""2.3-25 的事後分析：學生模型的兩個分數拆開看，聯邦幫到的是哪一個。

學生模型替一窗打兩個分數：填空（``fill``，遮住訊息猜回來，車上自己練）和老師教的分數（``head``，
從知識包學），對齊以後取大的。這裡只讀模擬考已經存好的分數，不打分、不訓練、不碰期末考的窗。
**沒有先登記**，是看過 2.3-25 的結果以後才做的。

    PYTHONPATH=src:scripts python scripts/student_score_parts.py --fed <2.3-25 的分數> \\
        --supp <2.3-23 的分數> --out <結果>

一、2.3-25 的 B（每台車自己練）和 D（聯邦），三種用法各自的成績。
二、2.3-22 藏起一類攻擊的 30 個模型（集中練，2.3-23 打的分）：知識包沒教過的那一類，三種用法
    各抓到多少。
三、推估：聯邦的知識包也藏起一類的話，B 跟 D 差多少。填空用 2.3-25 的，老師教的分數用第二部分的，
    拼起來算。**沒有真的練過這種模型**，只拿來決定值不值得做那個實驗。
"""

import argparse
from pathlib import Path

import numpy as np
import student_federated as fed
import student_final as final
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_supplement as supp
import student_teacher_compare as compare

from canfl.student import gates as G

WAYS = {"both": ("fill", "head"), "head": ("head",), "fill": ("fill",)}
TITLES = {
    "both": "兩個取大的（現行做法）",
    "head": "只用老師教的分數",
    "fill": "只用填空",
}
GROUPS, SEEDS = {"B": "每台車自己練", "D": "聯邦"}, G.SEEDS
FED_KEYS = ("auroc10", "tpr10_at_fpr1", "fpr_other", "fpr_own")
HELD_KEYS = ("auroc", "tpr_at_fpr1", "tpr_own")
GUESS_KEYS = (*HELD_KEYS, "fpr_other")


def only(z, kinds):
    return {k: v for k, v in z.items() if k.rsplit("|", 1)[1] in kinds}


def paired(a, b, keys):
    """同種子相減（a − b）：平均、95% 區間。"""
    return {k: G.interval(G.paired(a, b, k)) for k in keys}


def of_family(row, family):
    """一類攻擊的成績；有注入也有偽裝的，兩種各算再平均。"""
    found = [row["per_class"][n] for n in compare.classes_of(family)]
    return {k: float(np.mean([x[k] for x in found])) for k in HELD_KEYS}


def mean_of(rows, keys):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


# ---- 一、聯邦的 15 次 ----


def read_fed(folder):
    """(窗, {(組, 種子): {車: 分數}})。D 只有一個模型，每台車都用它。"""
    _, saved = fed.read_formal(folder)
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        windows = dict(z)
    fed.check_owners(windows)
    models = {}
    for name, (group, seed) in fed.names().items():
        if group in GROUPS:
            files = {f[:-3]: f"{name}|{f[:-3]}" for f in fed.weight_files(name, fed.CAR_NAMES)}
            z = {k: fed.read_scores(folder, run, saved[run]) for k, run in files.items()}
            models[group, seed] = {c: z.get(c, z.get("global")) for c in fed.CAR_NAMES}
    return windows, models


def federated(windows, models):
    out = {}
    for way, kinds in WAYS.items():
        rows = {
            g: {
                s: fed.average(
                    [fed.car_metrics(only(z, kinds), windows, c) for c, z in models[g, s].items()]
                )
                for s in SEEDS
            }
            for g in GROUPS
        }
        out[way] = {
            "groups": {
                g: {s: mean_of([r], FED_KEYS) for s, r in x.items()} for g, x in rows.items()
            },
            "D-B": paired(rows["D"], rows["B"], FED_KEYS),
        }
    return out


# ---- 二、知識包沒教過的攻擊 ----


def read_held(folder):
    """(窗, {(藏起來的類別, 種子): 分數})，只收老師模型教的那 30 個。"""
    plan, saved = (retest.read_json(folder / f"{n}.json") for n in ("result", "scores"))
    if plan["smoke"]:
        raise fed.FedError(f"停止：{folder} 是試跑")
    models = {}
    for name, (source, family, seed) in final.names().items():
        if source != final.TEACHER or family is None:
            continue
        run, who = f"{final.ROOT}/runs/{name}", supp.identity(name)
        if {k: plan["runs"].get(run, {}).get(k) for k in who} != who:
            raise fed.FedError(f"停止：{folder} 沒有 {run}，或記的是別的模型")
        models[family, seed] = supp.read_run(folder, run, saved)
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        return dict(z), models


def withheld(windows, models):
    labels, clean = windows["dev_label"], {n: windows[f"clean|{n}|index"] for n in mock.CLEAN}
    rows = {w: {s: {} for s in SEEDS} for w in WAYS}
    for (family, seed), z in models.items():
        for way, kinds in WAYS.items():
            found = mock.metrics(mock.fused_scores(only(z, kinds), clean), labels)
            rows[way][seed][family] = of_family(found, family)
    means = {
        w: {s: mean_of(list(x.values()), HELD_KEYS) for s, x in per.items()}
        for w, per in rows.items()
    }
    return {
        "per_seed": means,
        "both-head": paired(means["both"], means["head"], HELD_KEYS),
        "both-fill": paired(means["both"], means["fill"], HELD_KEYS),
        "families": {
            f: {w: mean_of([rows[w][s][f] for s in SEEDS], HELD_KEYS) for w in WAYS}
            for f in rr_jobs.FAMILIES
        },
    }


# ---- 三、推估 ----


def same_windows(a, b):
    keys = ("dev_label", "dev_uid", "cal_a_recording", "cal_b_recording")
    for k in (*keys, *(f"clean|{n}|index" for n in mock.CLEAN)):
        if not np.array_equal(a[k], b[k]):
            raise fed.FedError(f"停止：兩份分數用的窗不一樣（{k}）")


def forecast(windows, models, held):
    rows = {g: {s: [] for s in SEEDS} for g in GROUPS}
    for (group, seed), cars in models.items():
        for family in rr_jobs.FAMILIES:
            head = only(held[family, seed], WAYS["head"])
            for car, z in cars.items():
                row = fed.car_metrics(only(z, WAYS["fill"]) | head, windows, car)
                rows[group][seed].append(of_family(row, family) | {"fpr_other": row["fpr_other"]})
    means = {g: {s: mean_of(x, GUESS_KEYS) for s, x in per.items()} for g, per in rows.items()}
    return {"per_seed": means, "D-B": paired(means["D"], means["B"], GUESS_KEYS)}


# ---- 報表 ----


def value(per_seed, key):
    mean = float(np.mean([per_seed[s][key] for s in SEEDS]))
    return f"{mean:.4f}" if key.startswith("auroc") else mock.pct(mean)


def gap(found, key):
    return fed.show(found[key], not key.startswith("auroc"))


def readme(result):
    one, two, three = (result[k] for k in "一二三")
    out = [
        "# 兩個分數拆開看（2.3-25 的事後分析，只有模擬考）",
        "",
        "沒有先登記。平均是 5 個種子；區間是同種子相減的 95% 區間，偵測率和誤報的單位是百分點。",
        "",
        "## 一、聯邦幫到哪一個分數",
        "",
    ]
    head = ["", "", "10 類 AUROC", "誤報 1% 的偵測率", "別台車路況的誤報", "攻擊前誤報"]
    rows = []
    for way, found in one.items():
        per = found["groups"]
        rows += [[TITLES[way], GROUPS[g], *(value(per[g], k) for k in FED_KEYS)] for g in GROUPS]
        rows.append(["", "聯邦 − 自己練", *(gap(found["D-B"], k) for k in FED_KEYS)])
    out += mock.table(head, rows)
    out += ["## 二、知識包沒教過的攻擊（集中練，藏起一類，6 類平均）", ""]
    head = ["", "AUROC", "誤報 1% 的偵測率", "自己門檻的偵測率"]
    rows = [[TITLES[w], *(value(two["per_seed"][w], k) for k in HELD_KEYS)] for w in WAYS]
    for other in ("head", "fill"):
        title = f"兩個取大的 − {TITLES[other]}"
        rows.append([title, *(gap(two[f"both-{other}"], k) for k in HELD_KEYS)])
    out += mock.table(head, rows)
    rows = [
        [f"`{f}`", *(mock.pct(x[w]["tpr_at_fpr1"]) for w in WAYS)]
        for f, x in two["families"].items()
    ]
    out += mock.table(["誤報 1% 的偵測率", *TITLES.values()], rows)
    out += ["## 三、推估：聯邦的知識包也藏起一類（沒有真的練過）", ""]
    head = ["兩個取大的", "AUROC", "誤報 1% 的偵測率", "自己門檻的偵測率", "別台車路況的誤報"]
    rows = [[GROUPS[g], *(value(three["per_seed"][g], k) for k in GUESS_KEYS)] for g in GROUPS]
    rows.append(["聯邦 − 自己練", *(gap(three["D-B"], k) for k in GUESS_KEYS)])
    return "\n".join(out + mock.table(head, rows))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--fed", type=Path, required=True)
    parser.add_argument("--supp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"停止：{args.out} 已經存在，不覆蓋")
    windows, models = read_fed(args.fed)
    other, held = read_held(args.supp)
    same_windows(windows, other)
    result = {
        "note": "事後分析，沒有先登記；只有模擬考",
        "一": federated(windows, models),
        "二": withheld(other, held),
        "三": forecast(windows, models, held),
        "scores_sha256": {
            "fed": retest.sha(args.fed / "scores.json"),
            "supp": retest.sha(args.supp / "scores.json"),
        },
        "script_sha256": retest.sha(__file__),
    }
    args.out.mkdir(parents=True)
    retest.write_json(args.out / "result.json", result)
    (args.out / "README.md").write_text(readme(result), encoding="utf-8")
    print(readme(result))


if __name__ == "__main__":
    main()
