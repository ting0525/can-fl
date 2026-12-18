# ruff: noqa: E501
"""2.2-17：把 teacher_rerun_eval.py 的結果整理成表（results/teacher-rerun-20261203/README.md）。

    python scripts/teacher_rerun_report.py results/teacher-rerun-20261203
判定照事前登記（docs/steps/2.2-17-current-teacher-rerun.md），門檻數字寫死在這裡，不看結果調。
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
W = json.loads((OUT / "windows.json").read_text(encoding="utf-8"))
C = (
    json.loads((OUT / "captures.json").read_text(encoding="utf-8"))
    if (OUT / "captures.json").exists()
    else None
)
G, LAB = W["groups"], W["labels"]
win = W["windows"]

E1_BAR = 0.95002  # 1.5 epochs 三種子測試 AUROC 最高值（種子 2）
MORIANO_RERUN = 0.664  # 2.2-15 我們重跑 Moriano 方法，每類最好的 5 類平均
MORIANO_PAPER = 0.656
E4_MARGIN = 0.02
KOLTAI_PAPER_F1 = 0.9632
BLEVINS_PAPER_AUCPR = 0.876
CLS_ZH = {
    "fuzzing": "Fuzzing",
    "accelerator": "油門（Accelerator）",
    "correlated_signal": "相關訊號",
    "max_engine_coolant_temp": "冷卻液",
    "max_speedometer": "速度表",
    "reverse_light_off": "倒車燈關",
    "reverse_light_on": "倒車燈開",
}
MCAT_ZH = {
    "correlated": "相關訊號",
    "max_engine": "冷卻液",
    "max_speedo": "速度表",
    "light_off": "倒車燈關",
    "light_on": "倒車燈開",
}


def zh(k):
    return ("偽裝・" + CLS_ZH[k[5:]]) if k.startswith("masq_") else CLS_ZH.get(k, k)


def ms(xs, d=4, pct=False):
    xs = np.array(xs, float)
    f = 100 if pct else 1
    if len(xs) == 1:
        return f"{xs[0] * f:.{d}f}"
    return f"{xs.mean() * f:.{d}f} ± {xs.std(ddof=1) * f:.{d}f}"


def ci(v, d=4, pct=False):
    f = 100 if pct else 1
    return f"{v['diff'] * f:+.{d}f}（{v['ci95'][0] * f:+.{d}f}～{v['ci95'][1] * f:+.{d}f}）"


def mval(split, names, key):
    return [win[split]["models"][n][key] for n in names]


lines = [
    "# 2.2-17 用現在的老師重做重要實驗：結果",
    "",
    "自動產生：`scripts/teacher_rerun_report.py`（資料：`windows.json`、`captures.json`，"
    "程式 `scripts/teacher_rerun_eval.py`）。事前登記與判定規則見 "
    "[docs/steps/2.2-17-current-teacher-rerun.md](../../docs/steps/2.2-17-current-teacher-rerun.md)。"
    "平均 ± 標準差都是 3 個種子；門檻＝各老師自己的校準集 q99。",
    "",
]

# ---- E1 ----
cur = G["current"]
lines += [
    "## E1 現在的老師 3 個種子考測試集",
    "",
    "| 老師 | 開發集 10 類平均 AUROC | 測試合併 AUROC | 測試 12 類平均 | 注入 5 類 | 偽裝 5 類 | 偵測率 | 誤報率 | F1 | MCC | 1% 誤報下偵測率 |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for n in cur:
    d, t = win["dev"]["models"][n], win["test"]["models"][n]
    lines.append(
        f"| {n} | {d['macro_auc']:.4f} | {t['pooled_auc']:.4f} | {t['macro_auc']:.4f} | {t['inj5_auc']:.4f} | "
        f"{t['masq5_auc']:.4f} | {t['tpr'] * 100:.1f}% | {t['fpr'] * 100:.2f}% | {t['f1']:.3f} | {t['mcc']:.3f} | "
        f"{t['tpr_at_1pct_fpr'] * 100:.1f}% |"
    )
for g in ("current", "data15", "base", "nogap", "scratch"):
    ns = G[g]
    if len(ns) < 2:
        continue
    lines.append(
        f"| **{LAB[g]}** | {ms(mval('dev', ns, 'macro_auc'))} | {ms(mval('test', ns, 'pooled_auc'))} | "
        f"{ms(mval('test', ns, 'macro_auc'))} | {ms(mval('test', ns, 'inj5_auc'))} | {ms(mval('test', ns, 'masq5_auc'))} | "
        f"{ms(mval('test', ns, 'tpr'), 1, True)}% | {ms(mval('test', ns, 'fpr'), 2, True)}% | {ms(mval('test', ns, 'f1'), 3)} | "
        f"{ms(mval('test', ns, 'mcc'), 3)} | {ms(mval('test', ns, 'tpr_at_1pct_fpr'), 1, True)}% |"
    )
ok = all(win["test"]["models"][n]["pooled_auc"] > E1_BAR for n in cur)
lines += [
    "",
    f"判定（3 個種子的測試合併 AUROC 都 > {E1_BAR}）：**{'成立' if ok else '不成立'}**",
    "",
]
bs = win["bootstrap"]["group_mean"]
lines += [
    "3 種子平均的差（現在的老師減對照，bootstrap 95% 信賴區間，正常窗以錄製為單位重抽、攻擊窗在每類內重抽，2,000 次）：",
    "",
    "| 比較 | 合併 AUROC | 12 類平均 | 偽裝 5 類 | 偵測率 | 誤報率 | MCC |",
    "|---|---|---|---|---|---|---|",
]
for k, v in bs.items():
    g = k.split("-", 1)[1]
    lines.append(
        f"| 現在的老師 − {LAB[g]} | {ci(v['pooled_auc'])} | {ci(v['macro_auc'])} | {ci(v['masq5_auc'])} | "
        f"{ci(v['tpr'], 1, True)} 點 | {ci(v['fpr'], 2, True)} 點 | {ci(v['mcc'], 3)} |"
    )
lines.append("")

# 各類
lines += [
    "測試集各類 AUROC（現在的老師 3 種子平均；偵測率用校準門檻）：",
    "",
    "| 類別 | 窗口數 | AUROC | 偵測率 | 1.5 epochs 平均 AUROC |",
    "|---|---|---|---|---|",
]
for k, n in win["test"]["classes"].items():
    a = [win["test"]["models"][m]["per_class"][k]["auc"] for m in cur]
    r = [win["test"]["models"][m]["per_class"][k]["tpr"] for m in cur]
    o = [win["test"]["models"][m]["per_class"][k]["auc"] for m in G["data15"]]
    lines.append(f"| {zh(k)} | {n} | {ms(a)} | {ms(r, 1, True)}% | {np.mean(o):.4f} |")
lines.append("")

# ---- E2 ----
if C:
    cap = C["captures"]

    def grp(g):
        return [n for n in G[g] if n in cap]

    cc = grp("current")
    lines += [
        "## E2 文獻規則重算（29 段攻擊錄製整段逐條打分）",
        "",
        "### Moriano 2026（13 段偽裝錄製、180 組窗口設定）",
        "",
        "| 老師 | 5 類平均 | " + " | ".join(MCAT_ZH.values()) + " |",
        "|---|---|" + "---|" * 5,
    ]
    old = [
        json.loads((REPO / f"results/teacher-road-lit-v2/v2-amb-seg4-s{s}.json").read_text())[
            "moriano"
        ]["max"]
        for s in range(3)
    ]
    rows = [(LAB["current"], [cap[n]["moriano"]["max"] for n in cc])]
    for g in ("nogap", "scratch"):
        if grp(g):
            rows.append((LAB[g], [cap[n]["moriano"]["max"] for n in grp(g)]))
    rows.append(("v2 基線老師（2.2-13，舊結果）", old))
    for label, ms_ in rows:
        cells = [ms([m["mean_over_categories"] for m in ms_], 3)]
        cells += [ms([m["by_category"][c]["mean"] for m in ms_], 3) for c in MCAT_ZH]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append(
        "| Moriano 論文每類最好的方法 | 0.656 | "
        + " | ".join(f"{old[0]['by_category'][c]['paper_best'][1]:.2f}" for c in MCAT_ZH)
        + " |"
    )
    lines.append(f"| 我們重跑 Moriano 的方法（2.2-15） | {MORIANO_RERUN} | | | | | |")
    mo_cur = [cap[n]["moriano"]["max"]["mean_over_categories"] for n in cc]
    ok = len(mo_cur) == 3 and all(x > MORIANO_RERUN for x in mo_cur)
    lines += [
        "",
        f"判定（3 個種子的偽裝 5 類平均都 > {MORIANO_RERUN}）：**{'成立' if ok else '不成立'}**",
        "",
    ]

    lines += [
        "### Koltai 2026（16 段注入錄製接起來、1 秒窗口、門檻取最佳 F1）與 Blevins 2021（逐條 AUC-PR）",
        "",
        "| 老師 | Koltai AUC | Koltai 最佳 F1 | Koltai MCC | Koltai bACC | 校準門檻下 F1 | Blevins AUC-PR | Blevins AUROC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ko = [cap[n]["koltai"]["max"]["window_1.0s_time_label"] for n in cc if "koltai" in cap[n]]
    bl = [cap[n]["blevins"]["their_label"] for n in cc if "blevins" in cap[n]]
    if ko:
        lines.append(
            f"| {LAB['current']} | {ms([k['auc'] for k in ko])} | {ms([k['best_f1']['f1'] for k in ko], 3)} | "
            f"{ms([k['best_f1']['mcc'] for k in ko], 3)} | {ms([k['best_f1']['bacc'] for k in ko], 3)} | "
            f"{ms([k['val_p99']['f1'] for k in ko], 3)} | {ms([b['auc_pr_trapezoid'] for b in bl], 3)} | "
            f"{ms([b['auc_roc'] for b in bl], 3)} |"
        )
    ol = [
        json.loads((REPO / f"results/teacher-road-lit-v2/v2-amb-seg4-s{s}.json").read_text())
        for s in range(3)
    ]
    k0 = [o["koltai"]["max"]["window_1.0s_time_label"] for o in ol]
    b0 = [o["blevins"]["their_label"] for o in ol]
    lines.append(
        f"| v2 基線老師（舊結果） | {ms([k['auc'] for k in k0])} | {ms([k['best_f1']['f1'] for k in k0], 3)} | "
        f"{ms([k['best_f1']['mcc'] for k in k0], 3)} | {ms([k['best_f1']['bacc'] for k in k0], 3)} | — | "
        f"{ms([b['auc_pr_trapezoid'] for b in b0], 3)} | {ms([b['auc_roc'] for b in b0], 3)} |"
    )
    lines += [
        f"| 論文 | — | {KOLTAI_PAPER_F1:.4f}（最好的方法） | — | — | — | {BLEVINS_PAPER_AUCPR}（最好的方法） | — |",
        "",
    ]

    od = [cap[n]["odtl"] for n in cc if "odtl" in cap[n]]
    if od:
        lines += [
            "### CAN-ODTL 2023（近似規則：100 ms 格子、門檻用校準集）",
            "",
            f"門檻（3 種子）：q99.9 = {ms([o['threshold']['q99.9'] for o in od], 3)}、q99 = "
            f"{ms([o['threshold']['q99'] for o in od], 3)}；校準集共 {od[0]['benign_bins']} 個 100 ms 格子。",
            "",
            "| 類別 | 格子 AUROC | q99.9：macro-F1 | 誤報率 | 漏報率 | q99：macro-F1 | 誤報率 | 漏報率 | 論文 CAN-ODTL（F1／誤報／漏報） |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k in od[0]["by_class"]:
            v = [o["by_class"][k] for o in od]
            p = v[0]["paper_f1_fp_fn"]
            lines.append(
                f"| {zh(k)} | {ms([x['auc'] for x in v], 3)} | "
                + " | ".join(
                    f"{ms([x[q][m] for x in v], 1, True)}%"
                    for q in ("q99.9", "q99")
                    for m in ("macro_f1", "fpr", "fnr")
                )
                + f" | {p[0]}%／{p[1]}%／{p[2]}% |"
            )
        lines.append("")

    # ---- E3 ----
    af = [cap[n]["allfiles"] for n in cc if "allfiles" in cap[n]]
    if af:
        lines += [
            "## E3 所有攻擊錄製輪流評估（每個檔對同一個老師的 1,000 個測試正常窗）",
            "",
            "| 類別 | 檔數 | 3 個檔的平均 AUROC | 最低 | 最高 | 公開組的檔 | 驗證組的檔 | 測試組的檔 | 偵測率 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k in af[0]["by_kind"]:
            v = [a["by_kind"][k] for a in af]
            part = {
                p: np.mean([x["by_part"].get(p, np.nan) for x in v])
                for p in ("public", "val", "test")
            }
            lines.append(
                f"| {zh(k)} | {v[0]['files']} | {ms([x['auc_mean'] for x in v])} | "
                f"{np.mean([x['auc_min'] for x in v]):.4f} | {np.mean([x['auc_max'] for x in v]):.4f} | "
                + " | ".join(
                    "—" if np.isnan(part[p]) else f"{part[p]:.4f}"
                    for p in ("public", "val", "test")
                )
                + f" | {ms([x['tpr_mean'] for x in v], 1, True)}% |"
            )
        lines += [
            "",
            "| 組別 | 檔數 | 平均 AUROC（3 種子） | 不含冷卻液（看完結果後加的比較） |",
            "|---|---|---|---|",
        ]
        for p, zhp in (
            ("public", "公開組（老師訓練用的組，但只用了其中的正常錄製）"),
            ("val", "驗證組"),
            ("test", "測試組"),
        ):
            nc = [
                np.mean(
                    [
                        r["auc"]
                        for r in a["per_file"].values()
                        if r["part"] == p and "coolant" not in r["kind"]
                    ]
                )
                for a in af
            ]
            k = sum(
                1
                for r in af[0]["per_file"].values()
                if r["part"] == p and "coolant" not in r["kind"]
            )
            lines.append(
                f"| {zhp} | {af[0]['by_part'][p]['files']} | {ms([a['by_part'][p]['auc_mean'] for a in af])} | "
                f"{ms(nc)}（{k} 個檔） |"
            )
        lines += [
            "",
            "冷卻液只有 1 個檔，切分時只進測試組，所以測試組的平均被它拉低；不含冷卻液時三組一樣。",
            "",
        ]

# ---- E4 / E5 ----
lines += [
    "## E4 拿掉時間間隔、E5 從零訓練",
    "",
    "| 老師 | 種子 | 開發集 10 類平均 | 測試合併 AUROC | 注入 5 類 | 偽裝 5 類 | 偵測率 | 誤報率 | Moriano 偽裝 5 類 | 最低驗證損失 |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for g in ("current", "nogap", "scratch"):
    for n in G[g]:
        d, t = win["dev"]["models"][n], win["test"]["models"][n]
        mo = (
            C["captures"][n]["moriano"]["max"]["mean_over_categories"]
            if C and n in C["captures"]
            else None
        )
        cfg = win["config"][n]
        lines.append(
            f"| {LAB[g]} | {cfg['seed']} | {d['macro_auc']:.4f} | {t['pooled_auc']:.4f} | {t['inj5_auc']:.4f} | "
            f"{t['masq5_auc']:.4f} | {t['tpr'] * 100:.1f}% | {t['fpr'] * 100:.2f}% | "
            f"{'—' if mo is None else f'{mo:.3f}'} | {cfg.get('best_val') or float('nan'):.4f} |"
        )
lines.append("")
if C and len([n for n in G["nogap"] if n in C["captures"]]) == 3:
    a = np.mean([C["captures"][n]["moriano"]["max"]["mean_over_categories"] for n in G["current"]])
    b = np.mean([C["captures"][n]["moriano"]["max"]["mean_over_categories"] for n in G["nogap"]])
    lines.append(
        f"E4 判定（拿掉間隔的 Moriano 偽裝 5 類 3 種子平均 {b:.3f} ≥ 現在的老師 {a:.3f} − {E4_MARGIN} = {a - E4_MARGIN:.3f}）："
        f"**{'成立' if b >= a - E4_MARGIN else '不成立'}**"
    )
    lines.append("")
if len(G["scratch"]) == 3:
    pre = mval("dev", G["current"], "macro_auc")
    scr = mval("dev", G["scratch"], "macro_auc")
    ok_a = min(pre) > max(scr)
    pairs = win["bootstrap"]["paired_same_seed"]
    ok_b = all(pairs[f"scratch-s{s}"]["pooled_auc"]["ci95"][0] > 0 for s in range(3))
    lines.append(
        f"E5 判定：(a) 開發集預訓練最低 {min(pre):.4f} > 從零最高 {max(scr):.4f}：{'成立' if ok_a else '不成立'}；"
        f"(b) 測試合併 AUROC 同種子配對 95% 信賴區間都 > 0：{'成立' if ok_b else '不成立'} → "
        f"**{'預訓練有幫助' if ok_a and ok_b else '不成立'}**"
    )
    lines.append("")
pairs = win["bootstrap"]["paired_same_seed"]
if pairs:
    lines += [
        "同種子配對（現在的老師 − 對照，測試集，bootstrap 95% 信賴區間）：",
        "",
        "| 配對 | 合併 AUROC | 注入 5 類 | 偽裝 5 類 | 偵測率 | 誤報率 |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in pairs.items():
        lines.append(
            f"| {k} | {ci(v['pooled_auc'])} | {ci(v['inj5_auc'])} | {ci(v['masq5_auc'])} | "
            f"{ci(v['tpr'], 1, True)} 點 | {ci(v['fpr'], 2, True)} 點 |"
        )
    lines.append("")

(OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
