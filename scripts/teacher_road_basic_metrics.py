"""老師的 Accuracy、Precision、Recall、F1（Jiao 等 IEEE IoT-J 2025 式 13–16 的定義）＋混淆矩陣。

主要參考架構的論文只報這四個指標（二元：正常／攻擊）。這裡把我們的老師照同樣的定義算出來，另外：
- 標出門檻怎麼定（只用正常資料）和測試集的攻擊佔比（68%），這四個指標都跟這兩件事有關；
- 另算 AUROC、AP、平衡準確率、MCC（Jiao 沒報，但論文常見，見 docs/claims/C06）；
- 用同樣的偵測率、誤報率，換算成不同攻擊佔比時的數字（50%：Jiao 把兩類補到平衡；
  14.4%：v2 測試組實際的攻擊窗口佔比；1%）。Recall 和誤報率不受佔比影響，其他三個會變。

用法（repo 根目錄，Git Bash；新模型的分數要先抓回筆電，見 scripts/teacher_road_screen_eval.py）：
  uvx --python 3.11 --with numpy python -I scripts/teacher_road_basic_metrics.py
輸出：results/teacher-road-screen/basic-metrics.json、.md
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from canfl.teacher import screen  # noqa: E402

RUNS = Path.home() / "data" / "can-fl" / "teacher-road" / "runs"
OUT = REPO / "results" / "teacher-road-screen"
SHARES = (0.5, 0.144, 0.01)  # 換算用的攻擊佔比


def confusion(s_normal, s_attack, thr) -> dict:
    tp = int(np.sum(s_attack > thr))
    fn = int(len(s_attack) - tp)
    fp = int(np.sum(s_normal > thr))
    tn = int(len(s_normal) - fp)
    acc = (tp + tn) / (tp + tn + fp + fn)
    rec = tp / (tp + fn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    out = {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "accuracy": acc, "precision": prec}
    out |= {
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "balanced_accuracy": (rec + 1 - fpr) / 2,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "attack_share": len(s_attack) / (len(s_attack) + len(s_normal)),
    }
    return out


def average_precision(s_normal, s_attack) -> float:
    """AP（同 sklearn average_precision_score：同分的分數當同一個門檻）。"""
    s = np.concatenate([s_attack, s_normal])
    y = np.concatenate([np.ones(len(s_attack)), np.zeros(len(s_normal))])
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    prec = tp / (last + 1)
    rec = tp / len(s_attack)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def at_share(rec: float, fpr: float, pi: float) -> dict:
    """同樣的偵測率、誤報率，測試集攻擊佔比換成 pi 時的 Accuracy、Precision、F1。"""
    prec = rec * pi / (rec * pi + fpr * (1 - pi)) if rec * pi + fpr * (1 - pi) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": pi * rec + (1 - pi) * (1 - fpr), "precision": prec, "f1": f1}


def rows():
    """(名稱, 門檻來源, 正常分數, 攻擊分數)。"""
    for s in (0, 1, 2):  # 原本的老師：2.2-13 的分數（門檻＝開發正常 1,000 窗 q99）
        z = np.load(REPO / "results" / "teacher-road-v2" / f"v2-amb-seg4-s{s}" / "scores.npz")
        lab = z["labels"]
        thr = np.percentile(z["v_top"], 99)
        yield (
            f"原本 v2-amb-seg4-s{s}",
            "開發正常 1,000 窗 q99",
            z["s_top"][lab == 0],
            z["s_top"][lab > 0],
            thr,
        )
    for name in ("v2-amb-seg4-s0", "scr-data-s0"):  # 2.2-14：門檻＝校準集 8,334 窗 q99
        f = RUNS / name / "msgscores-final.npz"
        if not f.exists():
            continue
        z = np.load(f)
        s, lab = screen.window_scores(z["test_nll"]), z["test_label"]
        thr = np.percentile(screen.window_scores(z["cal_nll"]), 99)
        tag = "原本" if name.startswith("v2") else "新（全部公開資料）"
        yield f"{tag} {name}", "校準集 8,334 窗 q99", s[lab == 0], s[lab > 0], thr
    f = RUNS / "scr-data-s0" / "msgscores-dev.npz"
    if f.exists() and (RUNS / "scr-data-s0" / "msgscores-final.npz").exists():
        d = np.load(f)
        dn = screen.window_scores(d["dev_nll"])[d["dev_label"] == 0]
        z = np.load(RUNS / "scr-data-s0" / "msgscores-final.npz")
        s, lab = screen.window_scores(z["test_nll"]), z["test_label"]
        yield (
            "新（全部公開資料）scr-data-s0",
            "開發正常 1,000 窗 q99",
            s[lab == 0],
            s[lab > 0],
            np.percentile(dn, 99),
        )


def main():
    res = []
    for name, rule, neg, pos, thr in rows():
        c = confusion(neg, pos, float(thr))
        c |= {"auroc": screen._auc(neg, pos), "ap": average_precision(neg, pos)}
        c |= {"model": name, "threshold_rule": rule, "threshold": float(thr)}
        c["at_share"] = {f"{p:.1%}": at_share(c["recall"], c["fpr"], p) for p in SHARES}
        res.append(c)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "basic-metrics.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    md = ["# 老師的 Accuracy／Precision／Recall／F1（Jiao 2025 式 13–16）", ""]
    md += ["測試集 3,090 窗：正常 1,000、攻擊 2,090（攻擊佔 67.6%）；窗口分數＝最高 5 條平均。", ""]
    md += ["| 模型 | 門檻 | Accuracy | Precision | Recall | F1 | 誤報率 | TP | FN | FP | TN |"]
    md += ["|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res:
        md.append(
            f"| {c['model']} | {c['threshold_rule']} | {c['accuracy']:.3f} | "
            f"{c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['fpr']:.2%} | "
            f"{c['TP']} | {c['FN']} | {c['FP']} | {c['TN']} |"
        )
    md += ["", "補充（Jiao 沒報）：AUROC、AP 不看門檻；平衡準確率、MCC 不受攻擊佔比影響。", ""]
    md += ["| 模型 | 門檻 | AUROC | AP | 平衡準確率 | MCC |", "|---|---|---|---|---|---|"]
    for c in res:
        md.append(
            f"| {c['model']} | {c['threshold_rule']} | {c['auroc']:.4f} | {c['ap']:.4f} | "
            f"{c['balanced_accuracy']:.3f} | {c['mcc']:.3f} |"
        )
    md += ["", "同樣的 Recall、誤報率，換成不同攻擊佔比時（Accuracy／Precision／F1）：", ""]
    md += ["| 模型 | 門檻 | " + " | ".join(f"攻擊佔 {p:.1%}" for p in SHARES) + " |"]
    md += ["|---|---|" + "---|" * len(SHARES)]
    for c in res:
        cells = [
            "{accuracy:.3f}／{precision:.3f}／{f1:.3f}".format(**c["at_share"][f"{p:.1%}"])
            for p in SHARES
        ]
        md.append(f"| {c['model']} | {c['threshold_rule']} | " + " | ".join(cells) + " |")
    (OUT / "basic-metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
