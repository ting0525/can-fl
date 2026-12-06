"""2.2-20 老師的分欄位打分：分析（事前登記：docs/steps/2.2-20-teacher-field-scoring.md）。

結果出來前寫好。只讀主機二打好的 `msgscores-field.npz`（現在的老師 3 個種子），在筆電用 CPU 算。
4 種每條報文的分數（F0 原本平均、F1 ID＋間隔／位元組取大、F2 三欄位取大、F3 最大詞元），
窗口分數一律最高 5 條平均、門檻＝校準集 q99。只用開發集和人工攻擊挑，挑完才看測試集。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
        python scripts/teacher_field_20261206.py <runs> <輸出資料夾>
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from canfl.teacher import screen

HERE = Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")

CUR = ev.GROUPS["current"]
VARIANTS = ("F0", "F1", "F2", "F3")
LABEL = {
    "F0": "原本（全部詞元平均）",
    "F1": "ID＋間隔／位元組 分開取大",
    "F2": "ID／位元組／間隔 分開取大",
    "F3": "最可疑的詞元",
}
SYN = ("synins", "synlow", "synhigh")
COOLANT = ("max_engine_coolant_temp", "masq_max_engine_coolant_temp")
B, SEED = 2000, 20261206
ID, BYTE, GAP, OTHER = 0, 1, 2, 3
KEYS = ("pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr")


def _mean(s, c):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def msg_scores(z, key) -> dict[str, np.ndarray]:
    """每條報文 4 種分數，[窗口, 128]；NaN 是沒算到（窗口分數會跳過）。"""
    fs, fc = z[f"{key}_fsum"].astype(np.float64), z[f"{key}_fcnt"].astype(np.float64)
    head = _mean(fs[..., ID] + fs[..., GAP], fc[..., ID] + fc[..., GAP])
    byte = _mean(fs[..., BYTE], fc[..., BYTE])
    parts = [_mean(fs[..., f], fc[..., f]) for f in (ID, BYTE, GAP)]
    with np.errstate(invalid="ignore"):
        return {
            "F0": _mean(fs.sum(-1), fc.sum(-1)),
            "F1": np.fmax(head, byte),
            "F2": np.fmax(np.fmax(parts[0], parts[1]), parts[2]),
            "F3": z[f"{key}_tokmax"].astype(np.float64),
        }


def classes_of(lab, rec):
    out = {}
    for i in np.flatnonzero(lab > 0):
        out.setdefault(ev.cls_of(rec[i]), []).append(i)
    return {k: np.array(v) for k, v in sorted(out.items())}


def by_recording(lab, rec):
    normal = np.flatnonzero(lab == 0)
    return normal, {r: normal[rec[normal] == r] for r in np.unique(rec[normal])}


def summ(draws, point):
    d = np.asarray(draws)
    return {
        "diff": float(point),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
    }


def top5_entry(msg, pos):
    """被改／插的那條報文有沒有擠進窗口的最高 5 條（診斷用）。"""
    m = np.where(np.isnan(msg), -np.inf, msg)
    own = m[np.arange(len(pos)), pos]
    return float(((m > own[:, None]).sum(1) < 5).mean())


def per_seed(runs: Path, name: str) -> dict:
    z = np.load(runs / name / "msgscores-field.npz")
    sets = {k: msg_scores(z, k) for k in ("cal", "dev", "test", *SYN)}
    win = {k: {v: screen.window_scores(m) for v, m in d.items()} for k, d in sets.items()}
    thr = {v: float(np.percentile(win["cal"][v], 99)) for v in VARIANTS}
    out = {"run": name, "thresholds": thr, "dev": {}, "syn": {}, "test": {}, "check": {}}

    # 對照檢查：F0 要等於 2.2-17 存的開發集分數
    old = ev.load_set(runs / name, "dev")
    assert (old[1] == z["dev_idx"]).all()
    out["check"]["f0_vs_saved_dev_max_abs"] = float(np.nanmax(np.abs(sets["dev"]["F0"] - old[0])))
    out["check"]["tokens_by_field"] = z["cal_fcnt"].astype(np.int64).sum((0, 1)).tolist()

    lab, rec = z["dev_label"], z["dev_rec"].astype(str)
    dnorm, dcls = np.flatnonzero(lab == 0), classes_of(lab, rec)
    row = {int(w): i for i, w in enumerate(z["dev_idx"])}
    for v in VARIANTS:
        r = ev.metrics(win["dev"][v], thr[v], dnorm, dcls)
        out["dev"][v] = {k: r[k] for k in ("macro_auc", "pooled_auc", "fpr", "tpr")}
    for k in SYN:
        sidx = z[f"{k}_idx"]
        assert all(int(w) in row and lab[row[int(w)]] == 0 for w in sidx)
        neg_rows = np.array([row[int(w)] for w in sidx])
        out["syn"][k] = {}
        for v in VARIANTS:
            pos, neg = win[k][v], win["dev"][v][neg_rows]  # 配對：同一批沒改過的窗口
            out["syn"][k][v] = {
                "auc": ev.auc(neg, pos),
                "tpr": float((pos > thr[v]).mean()),
                "n": len(sidx),
                "in_top5": top5_entry(sets[k][v], z[f"{k}_pos"]),
            }

    lab, rec = z["test_label"], z["test_rec"].astype(str)
    tnorm, by_rec = by_recording(lab, rec)
    tcls = classes_of(lab, rec)
    for v in VARIANTS:
        r = ev.metrics(win["test"][v], thr[v], tnorm, tcls, True)
        out["test"][v] = {k: r[k] for k in KEYS} | {"per_class": r["per_class"]}
    out["_test"] = {"s": {v: win["test"][v] for v in VARIANTS}, "by_rec": by_rec, "cls": tcls}
    return out


def bootstrap(seeds: list[dict]) -> dict:
    """每個 F1～F3 − F0（3 種子平均），正常窗以錄製為單位、攻擊窗在每類內重抽。"""
    ref = seeds[0]["_test"]
    recs = list(ref["by_rec"])
    keys = ["pooled_auc", "macro_auc", "fpr", *COOLANT]
    rng = np.random.default_rng(SEED)
    draws = {v: {k: [] for k in keys} for v in VARIANTS}
    for _ in range(B):
        neg = np.concatenate(
            [ref["by_rec"][recs[j]] for j in rng.integers(0, len(recs), len(recs))]
        )
        cls = {k: idx[rng.integers(0, len(idx), len(idx))] for k, idx in ref["cls"].items()}
        for v in VARIANTS:
            acc = {k: [] for k in keys}
            for s in seeds:
                sc = s["_test"]["s"][v]
                r = ev.metrics(sc, s["thresholds"][v], neg, cls)
                for k in ("pooled_auc", "macro_auc", "fpr"):
                    acc[k].append(r[k])
                for c in COOLANT:
                    acc[c].append(ev.auc(sc[neg], sc[cls[c]]))
            for k in keys:
                draws[v][k].append(np.mean(acc[k]))
    point = {}
    for v in VARIANTS:
        point[v] = {
            k: float(np.mean([s["test"][v][k] for s in seeds])) for k in KEYS[:2] + ("fpr",)
        }
        for c in COOLANT:
            point[v][c] = float(np.mean([s["test"][v]["per_class"][c]["auc"] for s in seeds]))
    return {
        v: {
            k: summ(np.array(draws[v][k]) - np.array(draws["F0"][k]), point[v][k] - point["F0"][k])
            for k in keys
        }
        for v in VARIANTS[1:]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    seeds = [per_seed(runs, n) for n in CUR]

    mean = {
        "dev": {
            v: {k: float(np.mean([s["dev"][v][k] for s in seeds])) for k in ("macro_auc", "fpr")}
            for v in VARIANTS
        },
        "syn": {
            k: {
                v: {
                    m: float(np.mean([s["syn"][k][v][m] for s in seeds]))
                    for m in ("auc", "tpr", "in_top5")
                }
                for v in VARIANTS
            }
            for k in SYN
        },
    }
    # 挑選規則（事前登記）
    f0 = {
        "ins": mean["syn"]["synins"]["F0"]["tpr"],
        "low": mean["syn"]["synlow"]["F0"]["tpr"],
        "high": mean["syn"]["synhigh"]["F0"]["tpr"],
        "macro": mean["dev"]["F0"]["macro_auc"],
    }
    checks, passed = {}, []
    for v in VARIANTS[1:]:
        c = {
            "dev_macro": mean["dev"][v]["macro_auc"] >= f0["macro"] - 0.005,
            "synlow": mean["syn"]["synlow"][v]["tpr"] >= f0["low"] - 0.05,
            "synhigh": mean["syn"]["synhigh"][v]["tpr"] >= f0["high"] - 0.05,
            "dev_fpr": mean["dev"][v]["fpr"] <= 0.02,
        }
        gain = mean["syn"]["synins"][v]["tpr"] - f0["ins"]
        checks[v] = c | {"synins_gain": gain}
        if all(c.values()) and gain >= 0.05:
            passed.append((v, gain))
    chosen = "F0"
    if passed:
        top = max(g for _, g in passed)
        chosen = next(v for v, g in passed if g >= top - 0.01)  # 差不到 1 個百分點取簡單的

    test_mean = {
        v: {k: float(np.mean([s["test"][v][k] for s in seeds])) for k in KEYS} for v in VARIANTS
    }
    classes = sorted(seeds[0]["test"]["F0"]["per_class"])
    per_class = {
        v: {
            c: {
                m: float(np.mean([s["test"][v]["per_class"][c][m] for s in seeds]))
                for m in ("auc", "tpr")
            }
            for c in classes
        }
        for v in VARIANTS
    }
    worse = {
        v: {
            c: per_class[v][c]["auc"] - per_class["F0"][c]["auc"]
            for c in classes
            if per_class[v][c]["auc"] < per_class["F0"][c]["auc"] - 0.01
        }
        for v in VARIANTS[1:]
    }
    boot = bootstrap(seeds)
    guard = chosen != "F0" and (
        test_mean[chosen]["pooled_auc"] < test_mean["F0"]["pooled_auc"] - 0.01
    )
    for s in seeds:
        del s["_test"]
    res = {
        "preregistration": "docs/steps/2.2-20-teacher-field-scoring.md",
        "labels": LABEL,
        "per_seed": seeds,
        "mean": mean,
        "checks": checks,
        "passed": passed,
        "chosen": chosen,
        "guard_triggered": bool(guard),
        "test_mean": test_mean,
        "test_per_class": per_class,
        "classes_worse_than_f0_by_0.01": worse,
        "bootstrap_vs_f0": {"draws": B, "seed": SEED, "diff": boot},
        "rule": "synins 偵測率比 F0 高 ≥5 個百分點，且開發 macro 不低 >0.005、synlow／synhigh "
        "偵測率不低 >5 點、開發誤報 ≤2%；差 <1 點取簡單的。測試整體 AUROC 比 F0 低 >0.01 不自動換",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "field.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    for s in seeds:
        print(
            s["run"],
            "F0 vs saved dev:",
            round(s["check"]["f0_vs_saved_dev_max_abs"], 6),
            "tokens (id, byte, gap, other):",
            s["check"]["tokens_by_field"],
        )
    for v in VARIANTS:
        sy = mean["syn"]
        print(
            f"{v} 插一條 {sy['synins'][v]['tpr']:.3f}/{sy['synins'][v]['auc']:.3f}"
            f" 低頻改 {sy['synlow'][v]['tpr']:.3f} 高頻改 {sy['synhigh'][v]['tpr']:.3f}"
            f" 開發 macro {mean['dev'][v]['macro_auc']:.4f} 誤報 {mean['dev'][v]['fpr']:.3f}"
            f"｜測試 {test_mean[v]['pooled_auc']:.4f} 冷卻液 "
            f"{per_class[v][COOLANT[0]]['auc']:.3f}/{per_class[v][COOLANT[1]]['auc']:.3f}"
        )
    print("選定", chosen, "保險觸發" if guard else "")


if __name__ == "__main__":
    main()
