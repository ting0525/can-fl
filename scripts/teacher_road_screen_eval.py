"""2.2-14 篩選實驗的判斷（筆電，只用 numpy）。規則在 docs/steps/2.2-14-screening.md，看結果前寫好。

先把主機二的每條報文分數抓回筆電（不進 git）：
  R=~/data/can-fl/teacher-road/runs
  N="v2-amb-seg4-s0 v2-amb-seg4-s1 v2-amb-seg4-s2 scr-data-s0 scr-ep3-s0 scr-m30-s0"
  for n in $N scr-fold-s0; do
    mkdir -p $R/$n
    ssh fl-fleet "cd ~/data/can-fl/teacher-road/runs/$n &&
      tar cf - msgscores-* config.json train.json" | tar xf - -C $R/$n
  done
再執行（repo 根目錄，Git Bash）：
  P="uvx --python 3.11 --with numpy python -I scripts/teacher_road_screen_eval.py"
  $P dev
  $P fold [<變體>]
  $P final <凍結的模型> <變體>
輸出在 results/teacher-road-screen/。
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canfl.teacher import road, screen  # noqa: E402

RUNS = Path.home() / "data" / "can-fl" / "teacher-road" / "runs"
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "teacher-road-screen"
BASE = ["v2-amb-seg4-s0", "v2-amb-seg4-s1", "v2-amb-seg4-s2"]
CANDS = ["scr-m30-s0", "scr-ep3-s0", "scr-data-s0"]  # 成本由低到高（同分時取成本低的）
VARIANTS = ["nll", "nll-nofill", "conf", "conf-nofill"]
TEST_RECS = [
    "ambient_dyno_drive_benign_anomaly",
    "ambient_dyno_drive_extended_short",
    "ambient_highway_street_driving_long",
]
CAL_REC = "ambient_dyno_drive_extended_long"


def load(name: str, tag: str) -> dict:
    z = np.load(RUNS / name / f"msgscores-{tag}.npz")
    return {k: z[k] for k in z.files}


def scores(z: dict, key: str, variant: str) -> np.ndarray:
    msg = z[f"{key}_{'conf' if variant.startswith('conf') else 'nll'}"]
    drop = z[f"{key}_fff"] if variant.endswith("nofill") else None
    return screen.window_scores(msg, drop)


def dev_eval(name: str, variant: str) -> dict:
    z = load(name, "dev")
    s, lab = scores(z, "dev", variant), z["dev_label"]
    return screen.dev_metrics(s[lab == 0], s[lab > 0], lab[lab > 0], road.ATTACKS)


def write(stem: str, data: dict, md: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stem}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (OUT / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def consistency(name: str) -> dict:
    """基線用 nll 重打分，開發正常窗口要跟原本 scores.npz 的 v_top 一樣。

    同模型、同窗口、同遮法，只差 GPU 運算的非確定性。
    """
    p = REPO / "results" / "teacher-road-v2" / name / "scores.npz"
    if not p.exists():
        return {}
    old = np.load(p)
    z = load(name, "dev")
    n = len(old["val"])
    same_idx = bool(np.array_equal(z["dev_idx"][:n], old["val"]))
    new = scores(z, "dev", "nll")[:n]
    return {"same_windows": same_idx, "max_abs_diff": float(np.nanmax(np.abs(new - old["v_top"])))}


def cmd_dev() -> None:
    res = {"variants": {}, "consistency": {b: consistency(b) for b in BASE}}
    for b in BASE:
        res["variants"][b] = {v: dev_eval(b, v) for v in VARIANTS}
    # R1 分數變體
    ref = [res["variants"][b]["nll"] for b in BASE]
    chosen, why = "nll", {}
    best = None
    for v in VARIANTS[1:]:
        cur = [res["variants"][b][v] for b in BASE]
        d_tpr = np.mean([c["macro_tpr"] for c in cur]) - np.mean([r["macro_tpr"] for r in ref])
        wins = sum(c["macro_tpr"] > r["macro_tpr"] for c, r in zip(cur, ref, strict=True))
        d_auc = np.mean([c["macro_auc"] for c in cur]) - np.mean([r["macro_auc"] for r in ref])
        ok = d_tpr >= 0.01 and wins >= 2 and d_auc >= -0.005
        why[v] = {
            "d_macro_tpr": float(d_tpr),
            "seeds_better": int(wins),
            "d_macro_auc": float(d_auc),
        }
        why[v]["adopt"] = bool(ok)
        if ok and (best is None or d_tpr > best[1]):
            best = (v, d_tpr)
    if best:
        chosen = best[0]
    res["R1"] = {"chosen": chosen, "vs_nll": why}
    # R2 雜訊帶、R3 訓練候選
    base = [res["variants"][b][chosen] for b in BASE]
    band = [min(b["macro_tpr"] for b in base), max(b["macro_tpr"] for b in base)]
    base_auc = float(np.mean([b["macro_auc"] for b in base]))
    res["R2"] = {"band": band, "base_mean_auc": base_auc}
    cands = {}
    for c in CANDS:
        if not (RUNS / c / "msgscores-dev.npz").exists():
            continue
        m = {v: dev_eval(c, v) for v in VARIANTS}
        res["variants"][c] = m
        cur = m[chosen]
        promising = cur["macro_tpr"] > band[1] and cur["macro_auc"] >= base_auc - 0.005
        cands[c] = {"macro_tpr": cur["macro_tpr"], "macro_auc": cur["macro_auc"]}
        cands[c]["promising"] = bool(promising)
    good = [c for c in CANDS if cands.get(c, {}).get("promising")]
    frozen = "v2-amb-seg4-s0"
    if good:
        top = max(cands[c]["macro_tpr"] for c in good)
        frozen = next(c for c in good if top - cands[c]["macro_tpr"] < 0.005)  # 成本低的優先
    res["R3"] = {"candidates": cands, "frozen": frozen, "variant": chosen}
    md = ["# 2.2-14 開發集結果（scripts/teacher_road_screen_eval.py dev）", ""]
    md += ["門檻＝各自開發正常窗口第 99 百分位；macro＝10 類攻擊平均（含 Accelerator）。", ""]
    md += [
        "| 模型 | 變體 | macro TPR | macro AUROC | 不含 Accel TPR | 不含 Accel AUROC | coverage |"
    ]
    md += ["|---|---|---|---|---|---|---|"]
    for name, vs in res["variants"].items():
        for v, m in vs.items():
            md.append(
                f"| {name} | {v} | {m['macro_tpr']:.3f} | {m['macro_auc']:.4f} | "
                f"{m['macro_tpr_no_accel']:.3f} | {m['macro_auc_no_accel']:.4f} | "
                f"{m['coverage']:.3f} |"
            )
    md += ["", f"R1 採用的變體：**{chosen}**（{json.dumps(why, ensure_ascii=False)}）"]
    md += [
        f"R2 基線 3 種子 macro TPR 雜訊帶：{band[0]:.3f}–{band[1]:.3f}；平均 AUROC {base_auc:.4f}"
    ]
    md += [f"R3 候選：{json.dumps(cands, ensure_ascii=False)}；凍結：**{frozen}**"]
    md += ["", f"一致性檢查（nll 重打分 vs 原 scores.npz）：{json.dumps(res['consistency'])}"]
    names = sorted(
        {k for vs in res["variants"].values() for m in vs.values() for k in m["per_class"]}
    )
    md += ["", f"## 各類偵測率（{chosen}）", ""]
    md += ["| 模型 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for name, vs in res["variants"].items():
        pc = vs[chosen]["per_class"]
        md.append(f"| {name} | " + " | ".join(f"{pc[n]['tpr']:.2f}" for n in names) + " |")
    write("dev", res, md)


def cmd_fold(variant: str = "nll") -> None:
    z = load("scr-fold-s0", "fold")
    fit = ~np.isin(z["devnormal_rec"], TEST_RECS + [CAL_REC])
    dev = scores(z, "devnormal", variant)[fit]
    cal = scores(z, f"rec_{CAL_REC}", variant)
    thr_a = float(np.nanpercentile(cal, 99))
    thr_b = float(np.nanpercentile(dev, 99))
    res = {
        "variant": variant,
        "thr_a_cal_rec_q99": thr_a,
        "thr_b_dev_fit_q99": thr_b,
        "dev_fit_n": int(fit.sum()),
        "dev_fit_fpr_at_a": float(np.mean(dev > thr_a)),
        "cal_n": int(len(cal)),
        "test": {},
    }
    for r in TEST_RECS:
        s = scores(z, f"rec_{r}", variant)
        fb = float(np.mean(s > thr_b))
        band = "沒有崩潰的跡象" if fb <= 0.02 else ("有退化" if fb <= 0.05 else "泛化有疑慮")
        res["test"][r] = {
            "n": int(len(s)),
            "fpr_at_a": float(np.mean(s > thr_a)),
            "fpr_at_b": fb,
            "band_b": band,
            "q99": float(np.nanpercentile(s, 99)),
        }
    md = [f"# 2.2-14 錄製隔離（scr-fold-s0，{variant}）", ""]
    md += [f"門檻 (a) 校準錄製 {CAL_REC} 開頭 2 分鐘的 q99＝{thr_a:.3f}（{len(cal)} 窗）"]
    md += [f"門檻 (b) 8 個訓練錄製的開發正常窗口 q99＝{thr_b:.3f}（{int(fit.sum())} 窗）"]
    md += [f"對照：開發正常窗口（同錄製）在 (a) 下的誤報率 {res['dev_fit_fpr_at_a']:.2%}", ""]
    md += ["| 留出的錄製（開頭 2 分鐘） | 窗口 | (a) 誤報率 | (b) 誤報率 | 判讀（看 b） |"]
    md += ["|---|---|---|---|---|"]
    for r, v in res["test"].items():
        md.append(f"| {r} | {v['n']} | {v['fpr_at_a']:.2%} | {v['fpr_at_b']:.2%} | {v['band_b']} |")
    write(f"fold-{variant}", res, md)


def final_eval(name: str, variant: str) -> dict:
    z = load(name, "final")
    cal = scores(z, "cal", variant)
    thr = float(np.nanpercentile(cal, 99))
    s, lab, rec = scores(z, "test", variant), z["test_label"], z["test_rec"]
    neg, pos = s[lab == 0], s[lab > 0]
    acc = [k for k, v in road.ATTACKS.items() if v == "accelerator"][0]
    keep = (lab != acc) & (lab >= 0)
    per = {}
    for k, v in road.ATTACKS.items():
        a = s[lab == k]
        if len(a):
            per[v] = {"n": int(len(a)), "auc": screen._auc(neg, a), "tpr": float(np.mean(a > thr))}
    dyno = np.char.find(rec.astype(str), "_dyno_") >= 0
    nrec = rec.astype(str)[lab == 0]
    fp_by_rec = {
        r: [int(np.sum(neg[nrec == r] > thr)), int(np.sum(nrec == r))] for r in sorted(set(nrec))
    }
    # 診斷點：門檻取測試正常窗口的分位（不是部署成績，只拿來在相同誤報率下比兩個模型）
    diag = {f"{q:.1%}": float(np.mean(pos > np.quantile(neg, 1 - q))) for q in (0.01, 0.001)}
    return {
        "fp_by_recording": fp_by_rec,
        "diag_recall_at_test_fpr": diag,
        "threshold_cal_q99": thr,
        "cal_n": int(len(cal)),
        "auc": screen._auc(neg, pos),
        "auc_no_accel": screen._auc(neg, s[keep & (lab > 0)]),
        "tpr": float(np.mean(pos > thr)),
        "fpr": float(np.mean(neg > thr)),
        "fpr_dyno": float(np.mean(s[(lab == 0) & dyno] > thr)),
        "fpr_road": float(np.mean(s[(lab == 0) & ~dyno] > thr)),
        "per_attack": per,
    }


def cmd_final(frozen: str, variant: str) -> None:
    names = [frozen] if frozen == "v2-amb-seg4-s0" else [frozen, "v2-amb-seg4-s0"]
    res = {n: final_eval(n, variant) for n in names}
    md = [f"# 2.2-14 凍結後的測試集（{variant}；門檻＝校準集 8,334 窗的 q99；只有種子 0）", ""]
    md += [
        "| 模型 | 測試 AUC | 不含 Accel | 偵測率 | 誤報率 | 台架誤報 | 上路誤報 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in res.items():
        md.append(
            f"| {n} | {r['auc']:.4f} | {r['auc_no_accel']:.4f} | {r['tpr']:.1%} | {r['fpr']:.2%} | "
            f"{r['fpr_dyno']:.2%} | {r['fpr_road']:.2%} |"
        )
    md += ["", "診斷點（門檻取測試正常窗口的分位，只拿來在相同誤報率下比較）：", ""]
    md += ["| 模型 | 誤報 1% 時偵測率 | 誤報 0.1% 時偵測率 |", "|---|---|---|"]
    for n, r in res.items():
        d = r["diag_recall_at_test_fpr"]
        md.append(f"| {n} | {d['1.0%']:.1%} | {d['0.1%']:.1%} |")
    recs = sorted(next(iter(res.values()))["fp_by_recording"])
    md += ["", "測試正常窗口的誤報（校準門檻）按錄製：", ""]
    md += ["| 錄製 | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for rr in recs:
        cells = ["{}/{}".format(*r["fp_by_recording"][rr]) for r in res.values()]
        md.append(f"| {rr} | " + " | ".join(cells) + " |")
    att = list(next(iter(res.values()))["per_attack"])
    md += ["", "| 模型 | " + " | ".join(att) + " |", "|---|" + "---|" * len(att)]
    for n, r in res.items():
        md.append(
            f"| {n} AUC | " + " | ".join(f"{r['per_attack'][a]['auc']:.3f}" for a in att) + " |"
        )
        md.append(
            f"| {n} TPR | " + " | ".join(f"{r['per_attack'][a]['tpr']:.2f}" for a in att) + " |"
        )
    write("final", res, md)


DATA_SEEDS = [f"scr-data-s{s}" for s in range(3)]  # 2.2-16
NEW_BASE = [f"scr-base-s{s}" for s in range(3)]  # 基線設定＋分層選 checkpoint


def old_base_test(name: str) -> dict:
    """原本的基線只有 s0 打過校準集；不用門檻的指標三個種子都用 2.2-13 的 scores.npz 算
    （2.2-14 確認過跟 msgscore 重打分一樣，最大差 2.4e-7）。"""
    z = np.load(REPO / "results" / "teacher-road-v2" / name / "scores.npz")
    s, lab = z["s_top"], z["labels"]
    f = RUNS / name / "msgscores-final.npz"
    if f.exists() and not np.array_equal(np.load(f)["test_label"], lab):
        raise SystemExit(f"{name}：scores.npz 和 msgscores-final 的測試標籤不一樣")
    neg, pos = s[lab == 0], s[lab > 0]
    acc = [k for k, v in road.ATTACKS.items() if v == "accelerator"][0]
    per = {
        v: {"auc": screen._auc(neg, s[lab == k])}
        for k, v in road.ATTACKS.items()
        if (lab == k).any()
    }
    return {
        "auc": screen._auc(neg, pos),
        "auc_no_accel": screen._auc(neg, s[(lab > 0) & (lab != acc)]),
        "diag_recall_at_test_fpr": {
            f"{q:.1%}": float(np.mean(pos > np.quantile(neg, 1 - q))) for q in (0.01, 0.001)
        },
        "per_attack": per,
    }


def cmd_seeds() -> None:
    """2.2-16 的規則（docs/steps/2.2-16-scr-data-seeds.md，看結果前寫好）。"""
    groups = {"原本基線": BASE, "新流程基線": NEW_BASE, "新設定（全部公開資料）": DATA_SEEDS}
    res = {"models": {}}
    for g, names in groups.items():
        for n in names:
            r = old_base_test(n) if g == "原本基線" else {}
            if (RUNS / n / "msgscores-final.npz").exists():
                fe = final_eval(n, "nll")
                if g == "原本基線":  # 不用門檻的照 scores.npz（同上），只補校準門檻的
                    fe = {k: v for k, v in fe.items() if k not in r}
                r |= fe
                fp = r["fp_by_recording"]
                keep = [v for k, v in fp.items() if k != "ambient_dyno_drive_benign_anomaly"]
                r["fpr_no_benign"] = sum(a for a, _ in keep) / sum(b for _, b in keep)
            elif g != "原本基線":
                raise SystemExit(f"{n} 還沒有 msgscores-final.npz")
            r |= {f"dev_{k}": v for k, v in dev_eval(n, "nll").items() if k.startswith("macro")}
            res["models"][n] = r | {"group": g}
    m = res["models"]
    base_max = max(m[n]["auc"] for n in BASE + NEW_BASE)
    data = [m[n]["auc"] for n in DATA_SEEDS]
    ok = all(a > base_max for a in data)
    res["S1"] = {"data_aucs": data, "base_max": base_max, "stable": ok}
    res["S4"] = {n: m[n]["auc"] - m[o]["auc"] for n, o in zip(NEW_BASE, BASE, strict=True)}

    def ms(vals, f="{:.4f}"):
        vals = [v for v in vals if v is not None]
        if len(vals) < 2:
            return f.format(vals[0]) if vals else "—"
        return f.format(np.mean(vals)) + " ± " + f.format(np.std(vals, ddof=1))

    md = ["# 2.2-16 新設定 3 種子 vs 基線（scripts/teacher_road_screen_eval.py seeds）", ""]
    md += [
        "變體 nll；校準門檻＝校準集 8,334 窗的 q99；診斷點的門檻取測試正常窗口的分位"
        "（只拿來在相同誤報率下比）。原本基線 s1、s2 沒打校準集，校準門檻那幾欄空著。",
        "",
    ]
    cols = [
        ("測試 AUC", "auc", "{:.4f}"),
        ("不含 Accel", "auc_no_accel", "{:.4f}"),
        ("誤報 1% 偵測率", None, "{:.1%}"),
        ("誤報 0.1% 偵測率", None, "{:.1%}"),
        ("校準門檻偵測率", "tpr", "{:.1%}"),
        ("校準門檻誤報率", "fpr", "{:.2%}"),
        ("不含 benign_anomaly 誤報", "fpr_no_benign", "{:.2%}"),
        ("開發 macro TPR", "dev_macro_tpr", "{:.3f}"),
        ("開發 macro AUROC", "dev_macro_auc", "{:.4f}"),
    ]

    def val(n, i):
        k = cols[i][1]
        if k is None:
            return m[n]["diag_recall_at_test_fpr"]["1.0%" if i == 2 else "0.1%"]
        return m[n].get(k)

    md += ["| 模型 | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for gname, names in groups.items():
        for n in names:
            cells = []
            for i, c in enumerate(cols):
                v = val(n, i)
                cells.append("—" if v is None else c[2].format(v))
            md.append(f"| {n} | " + " | ".join(cells) + " |")
        cells = [ms([val(n, i) for n in names], c[2]) for i, c in enumerate(cols)]
        md.append(f"| **{gname} 3 種子** | " + " | ".join(cells) + " |")
    md += [
        "",
        f"**S1**：新設定 3 個種子的測試 AUC {'／'.join(f'{a:.4f}' for a in data)}；"
        f"6 個基線種子的最大值 {base_max:.4f} → "
        + ("**都超過，穩定提升**" if ok else "**沒有都超過，提升不穩定**（S2）"),
        "",
        "**S4** 分層選 checkpoint 本身（新流程基線 − 原本基線，同種子的測試 AUC）："
        + "、".join(f"{n} {d:+.4f}" for n, d in res["S4"].items()),
    ]
    att = list(m[DATA_SEEDS[0]]["per_attack"])
    md += ["", "## 各類測試 AUC（3 種子平均 ± 標準差）", ""]
    md += ["| 攻擊 | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for a in att:
        cells = [
            ms([m[n]["per_attack"][a]["auc"] for n in names], "{:.3f}") for names in groups.values()
        ]
        md.append(f"| {a} | " + " | ".join(cells) + " |")
    recs = sorted(m[DATA_SEEDS[0]]["fp_by_recording"])
    two = {k: v for k, v in groups.items() if k != "原本基線"}
    md += ["", "## 測試正常窗口的誤報按錄製（校準門檻，3 種子加總）", ""]
    md += ["| 錄製 | " + " | ".join(two) + " |", "|---|" + "---|" * len(two)]
    for rr in recs:
        cells = []
        for names in two.values():
            a = sum(m[n]["fp_by_recording"][rr][0] for n in names)
            b = sum(m[n]["fp_by_recording"][rr][1] for n in names)
            cells.append(f"{a}/{b}")
        md.append(f"| {rr} | " + " | ".join(cells) + " |")
    write("seeds", res, md)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dev":
        cmd_dev()
    elif cmd == "fold":
        for v in dict.fromkeys(["nll", *sys.argv[2:]]):
            cmd_fold(v)
    elif cmd == "final":
        cmd_final(sys.argv[2], sys.argv[3])
    elif cmd == "seeds":
        cmd_seeds()
