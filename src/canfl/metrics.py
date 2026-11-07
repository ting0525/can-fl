"""2.1 模型的指標（先做老師 2.2-7 要用的部分）。

- 門檻只用正常的驗證資料定：正常窗口分數的第 q 百分位（預設 99），等於允許約 1% 的誤報（D30）。
- 報 AUC（不看門檻，分數本身分不分得開）和設門檻後的 F1、誤報率、平衡準確率；每種攻擊分開報。
"""

import numpy as np
from sklearn.metrics import roc_auc_score

ATTACKS = {1: "dos", 2: "fuzzy", 3: "gear", 4: "rpm"}


def threshold(val_normal_scores: np.ndarray, q: float = 99.0) -> float:
    return float(np.percentile(np.asarray(val_normal_scores, float), q))


def evaluate(scores: np.ndarray, labels: np.ndarray, thr: float, names: dict | None = None) -> dict:
    """labels：0 正常，1–4 攻擊種類（docs/interfaces.md 第 0 節）。分數越大越可疑。"""
    s = np.asarray(scores, float)
    lab = np.asarray(labels)
    y = lab != 0
    pred = s > thr
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    out = {
        "n": int(len(s)),
        "auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
        "threshold": thr,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fpr,
        "balanced_acc": (rec + 1 - fpr) / 2,
        "per_attack": {},
    }
    for k, name in (names or ATTACKS).items():
        att = lab == k
        if not att.any():
            continue
        m = (lab == 0) | att
        out["per_attack"][name] = {
            "n": int(att.sum()),
            "auc": float(roc_auc_score(att[m], s[m])) if (lab == 0).any() else None,
            "recall": float(pred[att].mean()),
        }
    return out
