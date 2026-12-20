"""2.2-21：把 windows.json、captures.json 整理成 results/teacher-rerun-final-20261219/README.md。

python scripts/teacher_rerun_20261219_report.py results/teacher-rerun-final-20261219
"""

import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
FINAL = [
    "scr-data-ep3-s0-20261127",
    "scr-data-ep3-s1-confirm-20261129",
    "scr-data-ep3-s2-confirm-20261129",
]
TGROUPS = ("seg1", "bert", "sup", "dyno", "hwy", "n9831", "m30", "m10", "lr5", "seg2")
VARIANT_LABEL = {
    "nll": "NLL（定案）",
    "nll-nofill": "NLL，排除填充報文",
    "conf": "1－最大預測機率",
    "conf-nofill": "1－最大預測機率，排除填充報文",
}
# 登記裡寫的舊結論（2.2-21「判定規則」最後一段），只用來寫有沒有重現
OLD = {
    "seg1": "分段讀好於一次讀 128 條（舊 0.905 對 0.727）",
    "bert": "ModernBERT 好於 BERT（舊 0.915 對 0.817）",
    "dyno": "台架加上路好於只用台架（舊 0.911 對 0.884）",
    "n9831": "28,909 窗好於 9,831 窗（舊 0.948 對 0.911，1.5 輪）",
    "m30": "遮 30% 沒有比較好",
    "m10": "遮 10% 沒有比較好",
    "lr5": "學習率減半沒有比較好",
    "seg2": "切 2 段沒有比較好",
}


def run_name(g, s):
    return f"rr-{g}-s{s}-20261219"


def ms(values, d=4):
    v = np.asarray(values, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def ci(p, d=4):
    lo, hi = p["ci95"]
    return f"{p['mean']:+.{d}f}（{lo:+.{d}f}～{hi:+.{d}f}）"


def main():
    res = Path(sys.argv[1])
    w = json.loads((res / "windows.json").read_text(encoding="utf-8"))
    cap_path = res / "captures.json"
    c = json.loads(cap_path.read_text(encoding="utf-8")) if cap_path.exists() else {}
    label = w["labels"]
    win = w["windows"]
    mor = {n: r["moriano"]["mean_over_categories"] for n, r in c.get("captures", {}).items()}

    def names(g):
        return FINAL if g == "final" else [run_name(g, s) for s in SEEDS]

    def have(g):
        return all(n in win["dev"]["models"] for n in names(g))

    def col(g, key, metric):
        return [win[key]["models"][n][metric] for n in names(g)]

    md = [
        "# 2.2-21 用定案老師的設定重做舊老師的對照實驗",
        "",
        "自動產生：`scripts/teacher_rerun_20261219_report.py`（資料：`windows.json`、`captures.json`，"
        "程式 `scripts/teacher_rerun_20261219_eval.py`）。事前登記與判定規則見 "
        "[docs/steps/2.2-21-teacher-rerun-final.md](../../docs/steps/2.2-21-teacher-rerun-final.md)。"
        "平均 ± 標準差都是 3 個種子；門檻＝各老師自己的校準集（8,334 個正常窗）第 99 百分位。",
        "",
    ]
    if w.get("missing"):
        md += [f"**還沒有結果的老師**：{', '.join(w['missing'])}", ""]

    md += [
        "## 判定（定案－對照，同種子配對，95% 區間）",
        "",
        "| 對照組 | 開發集 10 類平均：定案 / 對照 | 測試整體 AUROC：定案 / 對照 "
        "| 差（開發） | 差（測試） | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for g in TGROUPS:
        if g not in win["paired"]:
            continue
        p = win["paired"][g]
        md.append(
            f"| {label[g]} | {ms(col('final', 'dev', 'macro_auc'))}"
            f" / {ms(col(g, 'dev', 'macro_auc'))}"
            f" | {ms(col('final', 'test', 'pooled_auc'))} / {ms(col(g, 'test', 'pooled_auc'))}"
            f" | {ci(p['dev_macro_auc'])} | {ci(p['test_pooled_auc'])}"
            f" | {p.get('verdict', '只報數字')} |"
        )
    md += [""]

    md += [
        "## 全部指標",
        "",
        "| 老師 | 開發 10 類 | 測試整體 | 測試 12 類 | 測試偽裝 5 類 | 偵測率 | 誤報率 "
        "| Moriano 偽裝 5 類 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in ("final", *TGROUPS):
        if not have(g):
            continue
        m = [mor[n] for n in names(g) if n in mor]
        md.append(
            f"| {label[g]} | {ms(col(g, 'dev', 'macro_auc'))} | {ms(col(g, 'test', 'pooled_auc'))}"
            f" | {ms(col(g, 'test', 'macro_auc'))} | {ms(col(g, 'test', 'masq5_auc'))}"
            f" | {ms(col(g, 'test', 'tpr'), 3)} | {ms(col(g, 'test', 'fpr'), 4)}"
            f" | {ms(m) if len(m) == 3 else '—'} |"
        )
    md += [""]

    hv = c.get("hwy_vs_moriano")
    if hv:
        vals = "、".join(f"{v:.4f}" for v in hv["values"])
        md += [
            "## 只用 `highway_long`：跟 Moriano 方法比",
            "",
            f"Moriano 偽裝 5 類，3 個種子：{vals}；我們重跑 Moriano 方法是 {hv['reference']}。"
            f"3 個種子都高於它：**{'是' if hv['all_above'] else '否'}**"
            f"{'' if len(hv['values']) == 3 else '（種子還沒到齊）'}。",
            "",
        ]

    md += [
        "## 拿掉位元組、只有 ID：Moriano 偽裝 5 類（只報數字）",
        "",
        "| 老師 | 種子 0 | 種子 1 | 種子 2 | 平均 ± 標準差 |",
        "|---|---|---|---|---|",
    ]
    for g in ("final", "nobytes", "idonly"):
        ns = FINAL if g == "final" else [f"scr-data-ep3-{g}-s{s}-20261206" for s in SEEDS]
        v = [mor.get(n) for n in ns]
        cells = " | ".join("—" if x is None else f"{x:.4f}" for x in v)
        md.append(
            f"| {label[g]} | {cells} | {ms([x for x in v if x is not None]) if all(v) else '—'} |"
        )
    md += [""]

    md += [
        "## 兩種分數算法（定案老師 3 個種子，只報數字）",
        "",
        "| 窗口分數 | 開發 10 類 | 測試整體 | 測試 12 類 | 測試偽裝 5 類 | 涵蓋率（測試） |",
        "|---|---|---|---|---|---|",
    ]
    sv = win["score_variants"]
    for v, name in VARIANT_LABEL.items():
        rows = [sv[n][v] for n in FINAL]
        md.append(
            f"| {name} | {ms([r['dev']['macro_auc'] for r in rows])}"
            f" | {ms([r['test']['pooled_auc'] for r in rows])}"
            f" | {ms([r['test']['macro_auc'] for r in rows])}"
            f" | {ms([r['test']['masq5_auc'] for r in rows])}"
            f" | {np.mean([r['test']['coverage'] for r in rows]):.3f} |"
        )
    md += [""]

    md += [
        "## 舊結論有沒有重現（不改判定）",
        "",
        "| 對照組 | 舊結論 | 這次（開發 10 類：定案 / 對照） | 這次判定 |",
        "|---|---|---|---|",
    ]
    for g, old in OLD.items():
        if g in win["paired"]:
            md.append(
                f"| {label[g]} | {old} | {ms(col('final', 'dev', 'macro_auc'))} / "
                f"{ms(col(g, 'dev', 'macro_auc'))} | {win['paired'][g]['verdict']} |"
            )
    md += [""]

    md += [
        "## 設定核對",
        "",
        "每個對照老師的 `config.json`：commit 是不是登記的 `ea97fd4`、"
        "跟定案老師只差登記的那幾個欄位、"
        "用哪張卡、有沒有被時間截斷。",
        "",
        "| 老師 | commit | 種子 | 跟定案老師的差別 | 符合登記 | GPU | 更新次數 | 時間截斷 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in win["config_check"].items():
        diff = ", ".join(f"{k}={v}" for k, v in sorted(r.get("diff", {}).items())) or "—"
        md.append(
            f"| {n} | {'✓' if r['commit_ok'] else '✗'} | {'✓' if r['seed_ok'] else '✗'} | {diff}"
            f" | {'✓' if r.get('diff_ok', True) else '✗'} | {r.get('gpu') or '—'}"
            f" | {r.get('updates', '—')} | {r.get('stopped_by_time', '—')} |"
        )
    md += [
        "",
        "## 這個資料夾的檔案",
        "",
        "| 檔案 | 內容 |",
        "|---|---|",
        "| `windows.json` | 開發、校準、測試集的指標、配對差、判定、兩種分數算法、設定核對"
        "（`teacher_rerun_20261219_eval.py` 產生） |",
        "| `captures.json` | 13 段偽裝錄製的 Moriano 規則，含拿掉位元組、只有 ID 的老師 |",
        "| `eval.log` | 上面兩個檔的產生紀錄（每個老師的 Moriano 和花的時間） |",
        "| `runs/<老師>/` | 每個對照老師的 `config.json`（訓練設定、commit、GPU）、"
        "`train.json`（每次驗證的損失）、`msgscores-final.json`（打分的集合大小）；"
        "監督式上限是 `config.json`、`metrics.json` |",
        "| `score-files-sha256.txt` | 逐條分數和整段打分（`*.npz`，不進 git）的 sha256；"
        "檔案在筆電 `C:\\Users\\asd45\\data\\can-fl\\teacher-road\\runs\\` "
        "和主機的 `~/data/can-fl/teacher-road/runs/` |",
        "",
        "權重（`best/`）不抓回筆電：一次讀 128 條、只用 `highway_long`、監督式上限在主機一，"
        "其他在主機二（12/20 起在 `/data/tim/can-fl`，`~/data/can-fl` 是捷徑）。",
    ]
    (res / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("wrote", res / "README.md")


if __name__ == "__main__":
    main()
