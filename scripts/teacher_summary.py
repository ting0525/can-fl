"""把老師的結果（results/teacher-road/）整理成 Markdown 表格，給步驟紀錄、看板和報告用。

先從主機一抓結果（筆電）：

    bash scripts/teacher_fetch.sh
    python scripts/teacher_summary.py > results/teacher-road/summary.md

D44 之前也整理 Car-Hacking 的 results/teacher/（表格裡 DoS、Fuzzy、Gear、RPM 那幾欄），舊版在
git tag archive/poc-car-hacking。
"""

import json
import sys
from pathlib import Path

R = (
    Path(__file__).resolve().parents[1]
    / "results"
    / (sys.argv[1] if len(sys.argv) > 1 else "teacher-road")
)
ATT = ("dos", "fuzzy", "gear", "rpm")
LABEL = {
    "mb15": "ModernBERT 預訓練，遮 15%",
    "mb30": "ModernBERT 預訓練，遮 30%",
    "mb15-seg4": "ModernBERT 預訓練，每 32 條一段讀",
    "scratch-seg4": "ModernBERT 從零訓練，每 32 條一段讀",
    "scratch": "ModernBERT 從零訓練（同超參數）",
    "scratch-lr5e-4": "ModernBERT 從零訓練（學習率 5e-4）",
    "bert": "BERT-base 預訓練（4 段×32 條）",
    "supervised": "監督式上限（用攻擊標籤）",
    "s-w128": "敏感度：128 條、整數毫秒",
    "s-w64": "敏感度：64 條",
    "s-w256": "敏感度：256 條",
    "s-ms01": "敏感度：間隔 0.1 毫秒",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def row(name, m):
    pa = m.get("per_attack", {})
    return (
        f"| {name} | {f(m.get('auc'), 4)} | "
        + " | ".join(f(pa.get(a, {}).get("auc"), 4) for a in ATT)
        + f" | {f(m.get('f1'))} | {f(m.get('fpr'))} | {f(m.get('recall'))} |"
    )


def by_attack(out):
    """ROAD 這類攻擊種類很多的：每種攻擊一列、每個模型一欄（測試 AUC，窗口平均）。"""
    runs = [(k, v) for k, v in LABEL.items() if (R / k / "metrics.json").exists()]
    ms = {k: load(R / k / "metrics.json")["mean"] for k, _ in runs}
    b = load(R / "baselines.json") or {}
    base = [("count_gaussian", "訊息數高斯"), ("gap_z", "間隔 z"), ("count_ocsvm", "OCSVM")]
    names = []
    for m in list(ms.values()) + [b.get(k, {}) for k, _ in base]:
        for a in m.get("per_attack", {}):
            if a not in names:
                names.append(a)
    head = (
        "| 攻擊 | 窗口數 | "
        + " | ".join(v for _, v in runs)
        + " | "
        + " | ".join(v for _, v in base)
        + " |"
    )
    out += [
        "### 每種攻擊的測試 AUC（窗口平均）",
        "",
        head,
        "|" + "---|" * (2 + len(runs) + len(base)),
    ]
    for a in names:
        n = next(
            (m["per_attack"][a]["n"] for m in ms.values() if a in m.get("per_attack", {})), "—"
        )
        cells = [f(ms[k]["per_attack"].get(a, {}).get("auc"), 4) for k, _ in runs]
        cells += [f(b.get(k, {}).get("per_attack", {}).get(a, {}).get("auc"), 4) for k, _ in base]
        out.append(f"| {a} | {n} | " + " | ".join(cells) + " |")
    out.append("")


def main():
    out = []
    if R.name != "teacher":
        by_attack(out)
    head = "| 模型 | AUC | DoS | Fuzzy | Gear | RPM | F1 | 誤報率 | 偵測率 |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    for agg, title in (("mean", "平均"), ("top5", "前 5 條平均"), ("max", "最大值")):
        out += [f"### 窗口分數取{title}", "", head, sep]
        for name, label in LABEL.items():
            m = load(R / name / "metrics.json")
            if m and agg in m:
                out.append(row(label, m[agg]))
        b = load(R / "baselines.json")
        if agg == "mean" and b:
            for k, label in (
                ("count_gaussian", "基準：訊息數高斯"),
                ("gap_z", "基準：同 ID 間隔 z 分數"),
                ("count_ocsvm", "基準：訊息數 OCSVM"),
            ):
                out.append(row(label, b[k]))
        out.append("")
    out += [
        "### 驗證組 AUC（挑設定用）",
        "",
        "| 模型 | 平均 | 前 5 條 | 最大值 |",
        "|---|---|---|---|",
    ]
    for name, label in LABEL.items():
        m = load(R / name / "metrics.json")
        if m and "val_auc" in m.get("mean", {}):
            out.append(
                f"| {label} | {f(m['mean']['val_auc'], 4)} | "
                f"{f(m.get('top5', {}).get('val_auc'), 4)} | {f(m['max']['val_auc'], 4)} |"
            )
    out += [
        "",
        "### 訓練",
        "",
        "| 模型 | 最低驗證損失 | 更新次數 | 分鐘 | 顯存峰值 GiB | 每窗口打分 ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, label in LABEL.items():
        h = load(R / name / "train.json")
        m = load(R / name / "metrics.json")
        if h:
            total = h.get("total_updates", h["updates"] if not h["stopped_by_time"] else "?")
            out.append(
                f"| {label} | {f(h['best_val'], 4)} | "
                f"{h['updates']}／{total} | "
                f"{h['minutes'][-1]} | {h['peak_gpu_gib']} | "
                f"{f(m['sec_per_window'] * 1000, 0) if m else '—'} |"
            )
    for name in LABEL:
        p = load(R / name / "pll-check.json")
        if p:
            out += [
                "",
                f"### 分組遮對照逐個遮（{name}，{p['windows']} 個窗口）",
                "",
                "| 項目 | 值 |",
                "|---|---|",
                f"| 窗口分數的 Spearman 相關 | {f(p['spearman_window'])} |",
                f"| 報文分數的 Spearman 相關 | {f(p['spearman_message'])} |",
                f"| AUC：分組遮 | {f(p['auc_grouped'])} |",
                f"| AUC：逐個遮 | {f(p['auc_pll'])} |",
                f"| 時間：分組遮／逐個遮（秒） | {p['seconds_grouped']:.0f}／"
                f"{p['seconds_pll']:.0f} |",
            ]
    ch = load(R / "chosen.json")
    if ch:
        out += ["", f"挑中：{ch['chosen']}（驗證組 AUC {f(ch['val_auc'], 4)}）"]
    for name in ("mb15", "mb30"):
        m = load(R / name / "metrics.json")
        if m and "fpr_by_source" in m["mean"]:
            out += [
                "",
                f"### 測試組誤報率按來源（{name}，平均分數）",
                "",
                "| 片段 | 正常窗口數 | 誤報率 |",
                "|---|---|---|",
            ]
            for src, v in m["mean"]["fpr_by_source"].items():
                out.append(f"| {src} | {v['n']} | {f(v['fpr'])} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
