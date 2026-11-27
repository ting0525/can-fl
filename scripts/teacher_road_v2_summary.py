"""2.2-13（D42）：整理 v2 老師的結果 → results/teacher-road-v2/summary.json、summary.md。

先把主機二的結果抓回來（每個 run 的 config、train、metrics、scores.npz）：
  for n in v2-amb-seg4-s{0,1,2} v2-dyno-seg4-s{0,1,2}; do
    ssh fl-fleet "cd ~/data/can-fl/teacher-road/runs &&
      tar cf - $n/config.json $n/train.json $n/metrics.json $n/scores.npz" |
      tar xf - -C results/teacher-road-v2/
  done
再執行（筆電）：
  uvx --python 3.12 --with numpy --with scikit-learn python -I scripts/teacher_road_v2_summary.py

舊切分（v1）的參考是 results/teacher-road/amb-seg4-s0/1/2（同設定、只用正常錄製訓練）。
新舊考卷不同，只能並排參考。分數一律用 top5（窗口裡分數最高 5 條的平均，D37），
門檻＝驗證組正常窗口第 99 百分位。
"""

import json
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "teacher-road-v2"
V1 = ROOT / "results" / "teacher-road"
GROUPS = {
    "v2_amb": [V2 / f"v2-amb-seg4-s{s}" for s in range(3)],
    "v2_dyno": [V2 / f"v2-dyno-seg4-s{s}" for s in range(3)],
    "v1_amb": [V1 / f"amb-seg4-s{s}" for s in range(3)],
}
NAMES = {
    "v2_amb": "v2：台架＋上路（主要）",
    "v2_dyno": "v2：只用台架（對照）",
    "v1_amb": "v1：台架＋上路（舊切分，參考）",
}
INJ5 = ["correlated_signal", "max_engine_coolant_temp", "max_speedometer", "reverse_light_off"]
INJ5 += ["reverse_light_on"]
MASQ5 = ["masq_" + k for k in INJ5]
ACCEL = 7  # road.LABELS["accelerator"]
KEYS = ["auc", "auc_no_accel", "f1", "fpr", "recall", "inj5", "masq5", "threshold", "auc_pr"]
KEYS += ["bal_acc", "mcc", "recall_at_fpr1", "recall_at_fpr01", "attack_share"]


def src_kind(name: str) -> str:
    if name.startswith("ambient_highway"):
        return "road"
    return "dyno" if name.startswith("ambient_") else "attack_file"


def extra(run: Path, thr: float) -> dict:
    """稽核建議的指標：不含 Accelerator 的 AUC、AUC-PR、平衡準確率、MCC、固定誤報率下的偵測率。"""
    z = np.load(run / "scores.npz")
    s, lab = z["s_top"], z["labels"]
    y = (lab > 0).astype(int)
    keep = lab != ACCEL
    neg = s[y == 0]
    pos = s[y == 1]
    return {
        "auc_no_accel": float(roc_auc_score(y[keep], s[keep])),
        "auc_pr": float(average_precision_score(y, s)),
        "bal_acc": float(((pos > thr).mean() + (neg <= thr).mean()) / 2),
        "mcc": float(matthews_corrcoef(y, (s > thr).astype(int))),
        # 固定誤報率：門檻取測試正常窗口的第 99、99.9 百分位（只當參考，不是我們挑門檻的方法）
        "recall_at_fpr1": float((pos > np.quantile(neg, 0.99)).mean()),
        "recall_at_fpr01": float((pos > np.quantile(neg, 0.999)).mean()),
        "attack_share": float(y.mean()),
    }


def one(run: Path) -> dict:
    t = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["top5"]
    fp, fpf = {}, {}
    for name, v in t["fpr_by_source"].items():
        a = fp.setdefault(src_kind(name), [0, 0.0])
        a[0] += v["n"]
        a[1] += v["fpr"] * v["n"]
        f = fpf.setdefault(name.rsplit("#", 1)[0], [0, 0.0])  # 按錄音加總（稽核建議）
        f[0] += v["n"]
        f[1] += v["fpr"] * v["n"]
    per = {k: v["auc"] for k, v in t["per_attack"].items()}
    trf = run / "train.json"
    tr = json.loads(trf.read_text(encoding="utf-8")) if trf.exists() else {}
    return {
        "run": run.name,
        "auc": t["auc"],
        "f1": t["f1"],
        "fpr": t["fpr"],
        "recall": t["recall"],
        "threshold": t["threshold"],
        "val_auc": t.get("val_auc"),
        "n_test": t["n"],
        "per_attack": per,
        "inj5": st.mean(per[k] for k in INJ5),
        "masq5": st.mean(per[k] for k in MASQ5),
        "fpr_by_kind": {k: {"n": n, "fp": round(s), "fpr": s / n} for k, (n, s) in fp.items()},
        "fpr_by_file": {k: {"n": n, "fp": round(s)} for k, (n, s) in fpf.items()},
        **extra(run, t["threshold"]),
        "best_val_loss": tr.get("best_val"),
        "updates": tr.get("updates"),
    }


def agg(xs: list[float]) -> dict:
    return {"mean": st.mean(xs), "std": st.stdev(xs) if len(xs) > 1 else 0.0, "each": xs}


out = {"note": "top5；門檻＝驗證組正常窗口第 99 百分位；v1 和 v2 的考卷不同", "groups": {}}
for g, runs in GROUPS.items():
    rows = [one(r) for r in runs if (r / "metrics.json").exists()]
    if not rows:
        continue
    kinds = sorted({k for r in rows for k in r["per_attack"]})
    fpk = {}
    for k in ("dyno", "road", "attack_file"):
        have = [r["fpr_by_kind"][k] for r in rows if k in r["fpr_by_kind"]]
        fpk[k] = {"n": sum(h["n"] for h in have), "fp": sum(h["fp"] for h in have)}
    fpf = {}
    for r in rows:
        for k, v in r["fpr_by_file"].items():
            a = fpf.setdefault(k, {"n": 0, "fp": 0})
            a["n"] += v["n"]
            a["fp"] += v["fp"]
    out["groups"][g] = {
        "fpr_by_file": fpf,
        "runs": rows,
        **{k: agg([r[k] for r in rows]) for k in KEYS},
        "per_attack": {k: agg([r["per_attack"][k] for r in rows]) for k in kinds},
        "fpr_by_kind": fpk,
    }
p = V2 / "baselines-v2-ambient.json"
if p.exists():
    b = json.loads(p.read_text(encoding="utf-8"))
    out["baselines_v2"] = {
        k: {"auc": v["auc"], "f1": v["f1"], "fpr": v["fpr"]}
        for k, v in b.items()
        if isinstance(v, dict)
    }
(V2 / "summary.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
)


def ms(d: dict, k: str, pct: bool = False) -> str:
    m, s = d[k]["mean"], d[k]["std"]
    return f"{m * 100:.1f}% ± {s * 100:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


L = ["# 2.2-13 v2 老師的結果（自動產生：scripts/teacher_road_v2_summary.py）", ""]
L += ["分數：窗口裡最高 5 條的平均；門檻：驗證組正常窗口第 99 百分位；3 個種子的平均 ± 標準差。"]
L += ["v1 和 v2 的考卷不同，只能並排參考。", ""]
L += ["| 老師 | 測試 AUC | 不含 Accelerator | F1 | 誤報率 | 偵測率 | 注入 5 類 | 偽裝 5 類 |"]
L += ["|---|---|---|---|---|---|---|---|"]
for g, d in out["groups"].items():
    cells = [ms(d, "auc"), ms(d, "auc_no_accel"), ms(d, "f1"), ms(d, "fpr", True)]
    cells += [ms(d, "recall", True), ms(d, "inj5"), ms(d, "masq5")]
    L.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
L += ["", "## 其他指標（稽核建議；3 個種子平均）", ""]
L += [
    "| 老師 | AP | 平衡準確率 | MCC | 誤報 1% 時偵測率（測試正常分位取門檻，診斷）"
    " | 誤報 0.1% 時偵測率（同左） | 攻擊佔測試集 |"
]
L += ["|---|---|---|---|---|---|---|"]
for g, d in out["groups"].items():
    ks = ("auc_pr", "bal_acc", "mcc", "recall_at_fpr1", "recall_at_fpr01")
    cells = [f"{d[k]['mean']:.3f}" for k in ks]
    L.append(
        f"| {NAMES[g]} | " + " | ".join(cells) + f" | {d['attack_share']['mean'] * 100:.0f}% |"
    )
L += ["", "F1 會受攻擊佔比影響，不能跟攻擊只佔幾 % 的論文（例如 Blevins 2021 的 3.9%）直接比。"]
L += ["", "## 每種攻擊的測試 AUC（3 個種子平均）", ""]
gs = list(out["groups"])
L.append("| 攻擊 | " + " | ".join(NAMES[g] for g in gs) + " |")
L.append("|---" * (len(gs) + 1) + "|")
for k in out["groups"][gs[0]]["per_attack"]:
    vals = [out["groups"][g]["per_attack"].get(k) for g in gs]
    L.append(f"| {k} | " + " | ".join(f"{v['mean']:.3f}" if v else "—" for v in vals) + " |")
L += ["", "## 誤報率按正常窗口的來源（3 個種子加總）", ""]
L += ["| 老師 | 台架 | 上路 | 攻擊錄製的正常時段 |", "|---|---|---|---|"]
for g, d in out["groups"].items():
    c = d["fpr_by_kind"]
    cells = [
        f"{c[k]['fp']}/{c[k]['n']}（{c[k]['fp'] / c[k]['n'] * 100:.1f}%）" if c[k]["n"] else "—"
        for k in c
    ]
    L.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
L += ["", "## 誤報率按錄音（3 個種子加總；只列正常錄音）", ""]
files = {k for d in out["groups"].values() for k in d["fpr_by_file"]}
files = sorted(k for k in files if k.startswith("ambient"))
L.append("| 錄音 | " + " | ".join(NAMES[g] for g in out["groups"]) + " |")
L.append("|---" * (len(out["groups"]) + 1) + "|")
for f in files:
    cells = []
    for d in out["groups"].values():
        v = d["fpr_by_file"].get(f)
        ok = v and v["n"]
        cells.append(f"{v['fp']}/{v['n']}（{v['fp'] / v['n'] * 100:.1f}%）" if ok else "—")
    L.append(f"| {f.removeprefix('ambient_')} | " + " | ".join(cells) + " |")
if "baselines_v2" in out:
    L += ["", "## 簡單基準（v2，訓練來源同主要老師）", ""]
    L += ["| 方法 | AUC | F1 | 誤報率 |", "|---|---|---|---|"]
    for k, v in out["baselines_v2"].items():
        L.append(f"| {k} | {v['auc']:.3f} | {v['f1']:.3f} | {v['fpr'] * 100:.1f}% |")
(V2 / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
