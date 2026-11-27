"""2.2-15：跟 Moriano 等 2026（JISA）比偽裝攻擊的驗收表。

三件事：
1. 重現：他們的 4 個方法用他們的程式重跑（scripts/moriano_rerun.py），照他們的 notebook
   （notebooks/Compute-performance-metrics-ROAD-average.ipynb：每段錄製逐格 roc_auc_score →
   同類 np.mean → 180 格的平均、標準差、中位數、最小、最大）算，跟論文表 2、表 4 比。
2. 驗證我們的評分規則（scripts/teacher_road_lit_eval.py 的 moriano）：
   (a) 窗口和標籤：他們程式實際產生的 ground_truth 跟我們的 moriano_windows 逐格比；
   (b) 老師的分數改用他們的切法（照抄 helpers.create_time_intervals 和判定條件、他們的時間軸和
       攻擊區間、同類用 np.mean）重算，跟我們的規則比。
3. 同一把尺的總表：論文、重跑的 4 個方法，我們的老師
   （12 段正常錄製 vs 只用 highway_long，各 3 種子）。

輸入都不進 git：~/data/can-fl/moriano-rerun/raw/、
~/data/can-fl/teacher-road/runs/<名稱>/capture-nll/、ROAD 原始檔和 frames 快取、
road/signal_extractions。輸出 results/moriano-rerun/compare.{json,md}。

  PYTHONPATH="src;scripts" uvx --python 3.11 --with numpy --with scikit-learn --with pandas \\
      python scripts/moriano_compare.py <frames 快取>
"""

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import teacher_road_lit_eval as L
from sklearn.metrics import roc_auc_score

from canfl.teacher import road

REPO = Path(__file__).resolve().parents[1]
DATA = Path.home() / "data" / "can-fl"
RAW = DATA / "raw" / "road"
SIG = RAW / "road" / "signal_extractions"
RERUN = {"hz100": DATA / "moriano-rerun" / "raw-hz100", "all": DATA / "moriano-rerun" / "raw"}
VARIANT_ZH = {"hz100": "B 只留 ≥ 90 Hz 的 ID", "all": "A 全部訊號"}
RUNS = DATA / "teacher-road" / "runs"
OUT = REPO / "results" / "moriano-rerun"
GRID = [(w, o) for w in range(50, 401, 50) for o in range(10, w + 1, 10)]
CATS = list(L.CATS.values())
CAT_ZH = {
    "correlated": "相關訊號",
    "max_engine": "冷卻液",
    "max_speedo": "速度表",
    "light_off": "倒車燈關",
    "light_on": "倒車燈開",
}
METHODS = {
    "distribution": "MatCorr-Distribution",
    "correlation": "MatCorr-Correlation",
    "DBSCAN": "Ganesan17",
    "AHC": "Moriano22",
}
TEACHERS = {
    "老師：12 段正常錄製（原本）": [f"v2-amb-seg4-s{s}" for s in range(3)],
    "老師：只用 highway_long（對齊 Moriano）": [f"v2-hwy-seg4-s{s}" for s in range(3)],
}
# 論文表 2（p.15）：(μ, σ, 中位數, 最小, 最大)
PAPER = {
    "correlated": {
        "distribution": (0.53, 0.06, 0.53, 0.38, 0.77),
        "correlation": (0.71, 0.07, 0.72, 0.54, 0.88),
        "DBSCAN": (0.49, 0.07, 0.49, 0.31, 0.66),
        "AHC": (0.35, 0.08, 0.34, 0.15, 0.60),
    },
    "max_engine": {
        "distribution": (0.36, 0.11, 0.36, 0.03, 0.68),
        "correlation": (0.38, 0.09, 0.37, 0.15, 0.83),
        "DBSCAN": (0.31, 0.11, 0.29, 0.04, 0.63),
        "AHC": (0.66, 0.13, 0.67, 0.00, 1.00),
    },
    "max_speedo": {
        "distribution": (0.44, 0.04, 0.43, 0.30, 0.58),
        "correlation": (0.32, 0.03, 0.31, 0.22, 0.40),
        "DBSCAN": (0.64, 0.03, 0.64, 0.56, 0.74),
        "AHC": (0.49, 0.03, 0.49, 0.42, 0.62),
    },
    "light_off": {
        "distribution": (0.68, 0.05, 0.69, 0.51, 0.76),
        "correlation": (0.59, 0.06, 0.58, 0.45, 0.72),
        "DBSCAN": (0.34, 0.05, 0.34, 0.24, 0.45),
        "AHC": (0.61, 0.06, 0.61, 0.44, 0.75),
    },
    "light_on": {
        "distribution": (0.42, 0.03, 0.43, 0.29, 0.55),
        "correlation": (0.42, 0.03, 0.42, 0.28, 0.51),
        "DBSCAN": (0.49, 0.03, 0.49, 0.42, 0.59),
        "AHC": (0.59, 0.03, 0.59, 0.51, 0.69),
    },
}
# 論文表 4（p.18）：TTW 的 180 格平均（ms），類別順序同 CATS
PAPER_TTW = {
    "distribution": (0.36, 0.35, 0.35, 0.35, 0.35),
    "correlation": (2.73, 2.61, 2.53, 2.63, 2.63),
    "DBSCAN": (3.73, 4.51, 3.58, 3.79, 3.79),
    "AHC": (10.45, 10.16, 10.45, 9.27, 9.27),
}


def cat_of(cap: str) -> str:
    return next(v for k, v in L.CATS.items() if cap.startswith(k))


def grid_stats(m: np.ndarray) -> dict:
    i, j = int(np.nanargmin(m)), int(np.nanargmax(m))
    return {
        "mean": float(np.nanmean(m)),
        "std": float(np.nanstd(m)),
        "median": float(np.nanmedian(m)),
        "min": float(m[i]),
        "min_at": GRID[i],
        "max": float(m[j]),
        "max_at": GRID[j],
    }


def auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def sig_meta(variant: str):
    """他們的時間軸長度和攻擊區間（同 moriano_rerun.py 的 _series：hz100 先濾 ID 再取最後一條）。"""
    meta = json.loads((SIG / "attacks" / "metadata.json").read_text(encoding="utf-8"))
    caps = sorted(k for k in meta if k.endswith("_masquerade"))
    out = {}
    for cap in caps:
        df = pd.read_csv(SIG / "attacks" / f"{cap}.csv", usecols=["Time", "ID"])
        rate = df["ID"].value_counts() / df["Time"].iloc[-1]
        kept = rate[rate >= 0.9 * 100].index
        if variant == "hz100":
            df = df[df["ID"].isin(kept)]
        t_last = float(df["Time"].iloc[-1])
        tid = int(meta[cap]["injection_id"], 16)  # 被偽裝的 ID：他們的前處理看不看得到
        out[cap] = {
            "T": float(np.arange(0, t_last, 0.01)[-1]),
            "interval": meta[cap]["injection_interval"],
            "target_id": f"0x{tid:x}",
            "target_hz": float(rate.get(tid, 0.0)),
            "target_kept": bool(variant == "all" or tid in kept),
            "ids": int(df["ID"].nunique()),
        }
    return out


def their_intervals(total_length, window, offset):
    """照抄 helpers.create_time_intervals（Moriano 等，MIT）。"""
    i = 0
    intervals = []
    while (i + window) < total_length:
        intervals.append((i, i + window))
        i = i + offset
    if i != total_length:
        intervals.append((i, total_length))
    return intervals


def their_label(iv, a, b) -> int:
    """照抄他們打分函式裡的判定條件。"""
    return int((iv[1] > a and iv[0] < a) or (iv[0] > a and iv[1] < b) or (iv[0] < b and iv[1] > b))


def rerun(caps, variant: str):
    """重跑結果照他們 notebook 的算法；也回傳他們程式產生的 ground_truth。"""
    res, gts = {}, {}
    for method in METHODS:
        if not all((RERUN[variant] / f"results_{c}_{method}_ROAD.json").exists() for c in caps):
            continue  # A（全部訊號）只跑完 distribution（見 2.2-15）
        per, ttw = {c: [] for c in CATS}, {c: [] for c in CATS}
        for cap in caps:
            f = RERUN[variant] / f"results_{cap}_{method}_ROAD.json"
            r = json.loads(f.read_text())
            cells = [r[f"{w}-{o}"] for w, o in GRID]
            per[cat_of(cap)].append([auc(c["ground_truth"], c["predict_proba"]) for c in cells])
            ttw[cat_of(cap)].append([c["ttw"] for c in cells])
            gts.setdefault(cap, [c["ground_truth"] for c in cells])
        res[method] = {}
        for c in CATS:
            m = np.mean(np.array(per[c]), 0)  # notebook 用 np.mean
            res[method][c] = grid_stats(m) | {"ttw_ms": float(np.mean(ttw[c]) * 1000)}
        res[method]["mean_over_categories"] = float(np.mean([res[method][c]["mean"] for c in CATS]))
    return res, gts


COOLANT = "max_engine_coolant_temp_attack_masquerade"
RERUN_4E7 = DATA / "moriano-rerun" / "raw-hz100_4e7"
WS = sorted({w for w, _ in GRID})


def coolant_4e7():
    """0x4e7 加回去（moriano_rerun.py 的 hz100_4e7，不是論文的設定），只跑冷卻液那段，跟 B 比。
    另算被改的訊號（0x4e7 的 Signal_2：攻擊前後 137、攻擊中固定 255）在每個窗口裡有沒有變動：
    他們每個窗口先丟掉沒變動的欄（helpers.compute_correlation_matrices），沒變動就看不到它。"""
    files = {
        v: {m: d / f"results_{COOLANT}_{m}_ROAD.json" for m in METHODS}
        for v, d in (("hz100", RERUN["hz100"]), ("hz100_4e7", RERUN_4E7))
    }
    if not all(f.exists() for fs in files.values() for f in fs.values()):
        return None
    out = {"methods": {}, "visible": {}}
    for m in METHODS:
        out["methods"][m] = {}
        for v, fs in files.items():
            r = json.loads(fs[m].read_text())
            cells = [r[f"{w}-{o}"] for w, o in GRID]
            a = [auc(c["ground_truth"], c["predict_proba"]) for c in cells]
            out["methods"][m][v] = grid_stats(np.array(a))
    # 時間軸和內插同 moriano_rerun._series（hz100_4e7），切法同 helpers.process_multivariate_signals
    df = pd.read_csv(SIG / "attacks" / f"{COOLANT}.csv")
    rate = df["ID"].value_counts() / df["Time"].iloc[-1]
    df = df[df["ID"].isin(set(rate[rate >= 0.9 * 100].index) | {0x4E7})]
    g = df[df["ID"] == 0x4E7]
    sig = np.interp(np.arange(0, df["Time"].iloc[-1], 0.01), g["Time"], g["Signal_2_of_ID"])
    n = len(sig)
    r = json.loads(files["hz100_4e7"]["AHC"].read_text())
    for w, o in GRID:
        starts = list(range(0, n - w, o))  # while i + w < n
        tail = starts[-1] + o if starts else 0
        wins = [(s, s + w) for s in starts] + ([(tail, n)] if tail != n else [])
        gt = np.array(r[f"{w}-{o}"]["ground_truth"])
        if len(wins) != len(gt):
            raise SystemExit(f"冷卻液 {w}-{o}：窗口數 {len(wins)} 對他們的 {len(gt)}")
        vis = np.array([sig[a:b].max() != sig[a:b].min() for a, b in wins])
        out["visible"][f"{w}-{o}"] = {
            "attack": float(vis[gt == 1].mean()),
            "normal": float(vis[gt == 0].mean()),
            "n_attack": int(gt.sum()),
        }
    return out


class Caps:
    """一個老師在 13 個偽裝錄製上的分數（給 L.moriano 用，只需要 .caps）。"""

    def __init__(self, segs, raw_meta, run: str):
        self.caps = {}
        for s in segs:
            name = s.name.split("#")[0]
            if not s.kind.startswith("masq_"):
                continue
            z = np.load(RUNS / run / "capture-nll" / f"{s.name.replace('#', '_')}.npz")
            if len(z["nll"]) != len(s.frames):
                raise SystemExit(f"{run} {name} 長度不合")
            self.caps[name] = {
                "frames": s.frames,
                "native": L.native_scores(z["nll"]),
                "interval": raw_meta[name]["injection_interval"],
                "kind": s.kind,
            }


def their_rule(d: Caps, sm: dict) -> dict:
    """老師的分數用他們的切法、時間軸、攻擊區間、np.mean 重算。"""
    per = {c: [] for c in CATS}
    for name, c in sorted(d.caps.items()):
        t = c["frames"].ts - c["frames"].ts[0]
        a, b = sm[name]["interval"]
        x = c["native"].astype(np.float64)
        rmax = L.RangeMax(x)
        row = []
        for w, o in GRID:
            iv = their_intervals(sm[name]["T"], w / 100, o / 100)
            ws = np.array([v[0] for v in iv])
            we = np.array([v[1] for v in iv])
            y = np.array([their_label(v, a, b) for v in iv])
            s = L.range_reduce(
                x, np.searchsorted(t, ws, "left"), np.searchsorted(t, we, "right"), "max", rmax
            )
            ok = ~np.isnan(s)
            row.append(auc(y[ok], s[ok]))
        per[cat_of(name)].append(row)
    out = {c: float(np.nanmean(np.mean(np.array(per[c]), 0))) for c in CATS}
    out["mean_over_categories"] = float(np.mean([out[c] for c in CATS]))
    return out


def label_check(gts, d: Caps) -> dict:
    """他們程式產生的 ground_truth 跟我們 moriano_windows 的標籤逐格比。"""
    cells = same_n = same_lab = prefix_same = 0
    first_diff, extra = [], []
    for name, c in sorted(d.caps.items()):
        t = c["frames"].ts - c["frames"].ts[0]
        a, b = c["interval"]
        for g, (w, o) in enumerate(GRID):
            _, _, lab = L.moriano_windows(float(t[-1]), a, b, w, o)
            theirs = np.array(gts[name][g])
            cells += 1
            if len(theirs) == len(lab):
                same_n += 1
                same_lab += int((theirs == lab.astype(int)).all())
            else:
                # 他們的時間軸終點是 100 Hz 格點的最後一點，我們是最後一條報文（差 < 10 ms），
                # 偶爾多一個極短的截斷窗口：比共同的前段
                k = min(len(theirs), len(lab))
                prefix_same += int((theirs[:k] == lab[:k].astype(int)).all())
                extra.append(abs(len(theirs) - len(lab)))
                if len(first_diff) < 5:
                    first_diff.append([name, w, o, len(theirs), len(lab)])
    return {
        "cells": cells,
        "same_window_count": same_n,
        "same_labels": same_lab,
        "diff_cells_prefix_same": prefix_same,
        "diff_cells_max_extra_windows": max(extra, default=0),
        "first_diffs": first_diff,
    }


def ms(vals, nd=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{st.mean(vals):.{nd}f} ± {st.stdev(vals):.{nd}f}"


def subsets(per_capture: dict) -> dict:
    """5 類平均：全部 13 段／拿掉 v2 驗證組的 4 段（挑設定時看過）／只留 v2 測試組的 5 段。"""
    files = json.loads((REPO / "results" / "teacher-road-v2" / "split-stats.json").read_text())
    part = files["v2"]["attack_files"]
    out = {}
    for key, keep in (
        ("all", lambda p: True),
        ("no_val", lambda p: p != "val"),
        ("test", lambda p: p == "test"),
    ):
        by = {}
        for name, v in per_capture.items():
            if keep(part[name.removesuffix("_masquerade")]):
                by.setdefault(cat_of(name), []).append(v)
        out[key] = float(np.mean([np.mean(v) for v in by.values()]))
    return out


def main(cache):
    segs = [s for s in road.load_segments(RAW, cache=Path(cache)) if s.kind.startswith("masq_")]
    raw_meta = json.loads(
        (RAW / "road" / "attacks" / "capture_metadata.json").read_text(encoding="utf-8")
    )
    sms = {v: sig_meta(v) for v in RERUN}
    caps = list(sms["hz100"])
    res = {"grid": len(GRID), "captures": caps, "paper": PAPER, "paper_ttw": PAPER_TTW}
    res |= {"rerun": {}, "label_check": {}}
    reruns = {v: rerun(caps, v) for v in RERUN}
    variants = [v for v in RERUN if reruns[v][0]]  # 至少一個方法 13 段都跑完
    res["variants"] = variants
    # 時間軸、攻擊區間：他們（訊號 CSV、signal_extractions 的 metadata）
    # vs 我們（原始報文、capture_metadata）
    ref = Caps(segs, raw_meta, TEACHERS[next(iter(TEACHERS))][0])
    res["timebase"] = {
        n: {
            "T_raw": float(c["frames"].ts[-1] - c["frames"].ts[0]),
            "interval_raw": c["interval"],
            "interval_signal": sms[variants[0]][n]["interval"],
        }
        | {f"T_{v}": sms[v][n]["T"] for v in variants}
        for n, c in ref.caps.items()
    }
    res["targets"] = {
        n: {k: sms["hz100"][n][k] for k in ("target_id", "target_hz")}
        | {f"kept_{v}": sms[v][n]["target_kept"] for v in variants}
        | {f"ids_{v}": sms[v][n]["ids"] for v in variants}
        for n in caps
    }
    for v in variants:
        rr, gts = reruns[v]
        res["rerun"][v] = rr
        res["label_check"][v] = label_check(gts, ref)
    res["teachers"] = {}
    for label, runs in TEACHERS.items():
        rows = []
        for run in runs:
            if not (RUNS / run / "capture-nll").is_dir():
                continue
            d = Caps(segs, raw_meta, run)
            ours = L.moriano(d, "max")
            row = {c: ours["by_category"][c]["mean"] for c in CATS}
            row |= {"mean_over_categories": ours["mean_over_categories"], "run": run}
            row["per_capture"] = ours["per_capture_mean"]
            row["subsets"] = subsets(ours["per_capture_mean"])
            row["their_rule"] = {v: their_rule(d, sms[v]) for v in variants}
            rows.append(row)
        res["teachers"][label] = rows
    res["coolant_4e7"] = coolant_4e7()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (OUT / "compare.md").write_text(render(res), encoding="utf-8")
    print(render(res))


def best(rr_or_paper, c, paper=False):
    if paper:
        m = max(METHODS, key=lambda m: PAPER[c][m][0])
        return PAPER[c][m][0], m
    m = max(METHODS, key=lambda m: rr_or_paper[m][c]["mean"])
    return rr_or_paper[m][c]["mean"], m


def render(res) -> str:
    vs, rr, md = res["variants"], res["rerun"], []
    md += ["# 2.2-15 跟 Moriano 2026 比偽裝攻擊（自動產生：scripts/moriano_compare.py）", ""]
    md += [
        "13 個偽裝錄製、180 組 (ω, δ)；每段錄製逐格算 AUC-ROC，同類平均，再對 180 格取平均（μ）。",
        "前處理："
        + "；".join(VARIANT_ZH[v] for v in vs)
        + "（他們沒公開這一步，見 scripts/moriano_rerun.py 的 variant()）。",
        "",
    ]
    md += [
        "## 1. 重現論文表 2：他們的 4 個方法的 μ（論文／"
        + "／".join(VARIANT_ZH[v] for v in vs)
        + "）",
        "",
    ]
    full = [v for v in vs if len(rr[v]) == len(METHODS)]

    def mu(v, m, c):
        return f"{rr[v][m][c]['mean']:.2f}" if m in rr[v] else "—"

    md += ["| 類別 | " + " | ".join(METHODS.values()) + " |", "|---|" + "---|" * len(METHODS)]
    for c in CATS:
        cells = ["／".join([f"{PAPER[c][m][0]:.2f}"] + [mu(v, m, c) for v in vs]) for m in METHODS]
        md.append(f"| {CAT_ZH[c]} | " + " | ".join(cells) + " |")
    md += [
        "",
        "「—」：A 只跑完 MatCorr-Distribution（B 已經對上論文，A 改當敏感度，見步驟紀錄）。",
        "",
    ]
    md += ["跟論文的 μ 比（只算有跑完的方法）：", ""]
    md += ["| 前處理 | 比了幾格 | 平均差 | 最大差 | 差 ≤ 0.05 | 差 ≤ 0.10 | 每類最好的，5 類平均 |"]
    md += ["|---|---|---|---|---|---|---|"]
    pbest = np.mean([best(None, c, paper=True)[0] for c in CATS])
    md.append(f"| 論文 | — | — | — | — | — | {pbest:.3f} |")
    for v in vs:
        d = [abs(PAPER[c][m][0] - rr[v][m][c]["mean"]) for c in CATS for m in rr[v]]
        b = f"{np.mean([best(rr[v], c)[0] for c in CATS]):.3f}" if v in full else "—"
        md.append(
            f"| {VARIANT_ZH[v]} | {len(d)} | {np.mean(d):.3f} | {np.max(d):.3f} | "
            f"{sum(x <= 0.05 for x in d)} | {sum(x <= 0.10 for x in d)} | {b} |"
        )
    md += ["", "## 2. 我們的評分規則對不對", ""]
    md += ["(a) 他們程式產生的窗口標籤 vs 我們 `moriano_windows` 的標籤（13 段 × 180 組）：", ""]
    md += [
        "| 前處理 | 格數 | 窗口數一樣 | 其中標籤完全一樣 | 窗口數不一樣 "
        "| 其中共同前段標籤一樣 | 最多差幾個窗口 |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in vs:
        lc = res["label_check"][v]
        n_diff = lc["cells"] - lc["same_window_count"]
        md.append(
            f"| {VARIANT_ZH[v]} | {lc['cells']} | {lc['same_window_count']} "
            f"| {lc['same_labels']} | {n_diff} | {lc['diff_cells_prefix_same']} "
            f"| {lc['diff_cells_max_extra_windows']} |"
        )
    md += [
        "",
        "窗口數不一樣的原因：他們的時間軸終點是 100 Hz 格點的最後一點，我們是最後一條報文"
        "（差 < 10 ms），偶爾在尾端多一個極短的截斷窗口。攻擊區間兩邊完全一樣"
        "（compare.json 的 timebase）。",
    ]
    md += [
        "",
        "(b) 老師的分數改用他們的切法、時間軸、攻擊區間、同類 np.mean 重算（5 類平均）：",
        "",
    ]
    md += [
        "| 老師 | 種子 | 我們的規則 | "
        + " | ".join(f"他們的切法（{VARIANT_ZH[v]}）| 差" for v in vs)
        + " |",
        "|---|---|---|" + "---|---|" * len(vs),
    ]
    for label, rows in res["teachers"].items():
        for r in rows:
            a = r["mean_over_categories"]
            cells = []
            for v in vs:
                b = r["their_rule"][v]["mean_over_categories"]
                cells += [f"{b:.4f}", f"{b - a:+.4f}"]
            md.append(f"| {label} | {r['run'][-1]} | {a:.4f} | " + " | ".join(cells) + " |")
    c4 = [i for i, c in enumerate(CATS) if c != "max_engine"]  # 不含冷卻液（見第 6 節）

    def m4(xs):
        return float(np.mean([xs[i] for i in c4]))

    md += ["", "## 3. 同一把尺的總表（5 類 μ 和 5 類平均）", ""]
    md += [
        "| 方法 | 訓練資料 | "
        + " | ".join(CAT_ZH[c] for c in CATS)
        + " | 5 類平均 | 4 類平均（不含冷卻液） |"
    ]
    md += ["|---|---|" + "---|" * (len(CATS) + 2)]
    pb = [best(None, c, paper=True)[0] for c in CATS]
    md.append(
        "| Moriano 4 方法每類挑最好的（論文） | highway_long 整段（約 1 小時） | "
        + " | ".join(f"{x:.2f}" for x in pb)
        + f" | **{pbest:.3f}** | {m4(pb):.3f} |"
    )
    for v in full:
        b = [best(rr[v], c)[0] for c in CATS]
        md.append(
            f"| Moriano 4 方法每類挑最好的（重跑，{VARIANT_ZH[v]}） | highway_long 整段 | "
            + " | ".join(f"{x:.2f}" for x in b)
            + f" | **{np.mean(b):.3f}** | {m4(b):.3f} |"
        )
    p22 = [PAPER[c]["AHC"][0] for c in CATS]
    md.append(
        "| Moriano22 單一方法（論文） | highway_long 整段 | "
        + " | ".join(f"{x:.2f}" for x in p22)
        + f" | {np.mean(p22):.3f} | {m4(p22):.3f} |"
    )
    for label, rows in res["teachers"].items():
        if not rows:
            continue
        data = (
            "highway_long 的公開塊（9,831 窗）"
            if "highway" in label
            else "12 段正常錄製的公開塊（9,831 窗）"
        )
        md.append(
            f"| **{label}**（{len(rows)} 種子） | {data} | "
            + " | ".join(ms([r[c] for r in rows]) for c in CATS)
            + f" | **{ms([r['mean_over_categories'] for r in rows])}** "
            + f"| {ms([m4([r[c] for c in CATS]) for r in rows])} |"
        )
    md += ["", "## 4. 老師：有沒有用到挑設定時看過的錄製（5 類平均，3 種子）", ""]
    md += ["| 老師 | 全部 13 段 | 拿掉 v2 驗證組 4 段 | 只留 v2 測試組 5 段 |", "|---|---|---|---|"]
    for label, rows in res["teachers"].items():
        if rows:
            md.append(
                f"| {label} | "
                + " | ".join(ms([r["subsets"][k] for r in rows]) for k in ("all", "no_val", "test"))
                + " |"
            )
    md += ["", "## 5. 每個窗口的測試時間 TTW（ms，180 格、5 類平均）", ""]
    md += [
        "| 方法 | 論文（AMD EPYC 7702） | "
        + " | ".join(f"重跑，{VARIANT_ZH[v]}" for v in vs)
        + " |",
        "|---|---|" + "---|" * len(vs),
    ]
    for m, name in METHODS.items():
        cells = [
            f"{np.mean([rr[v][m][c]['ttw_ms'] for c in CATS]):.2f}" if m in rr[v] else "—"
            for v in vs
        ]
        md.append(f"| {name} | {np.mean(PAPER_TTW[m]):.2f} | " + " | ".join(cells) + " |")
    md += ["", "重跑的 TTW 是筆電和主機二多個行程同時跑時量的，只看數量級。", ""]
    md += ["## 6. 他們的前處理看不看得到被偽裝的訊號", ""]
    md += [
        "| 類別 | 錄製數 | 被偽裝的 ID | 這個 ID 的頻率 | "
        + " | ".join(f"{VARIANT_ZH[v]}：留下的 ID 數／目標留下嗎" for v in vs)
        + " |",
        "|---|---|---|---|" + "---|" * len(vs),
    ]
    tg = res["targets"]
    for c in CATS:
        ns = [n for n in tg if cat_of(n) == c]
        ids = sorted({tg[n]["target_id"] for n in ns})
        hz = sorted({f"{tg[n]['target_hz']:.0f}" for n in ns})
        kept = [
            f"{'、'.join(sorted({str(tg[n][f'ids_{v}']) for n in ns}))} 個，目標"
            + ("留下" if all(tg[n][f"kept_{v}"] for n in ns) else "**濾掉**")
            for v in vs
        ]
        md.append(
            f"| {CAT_ZH[c]} | {len(ns)} | {'、'.join(ids)} | {'、'.join(hz)} Hz | "
            + " | ".join(kept)
            + " |"
        )
    md += [
        "",
        "B（對上論文的那種）只濾掉冷卻液的目標 ID：冷卻液那段錄製照樣評分，"
        "但分數只來自其他 ID 的訊號，所以他們冷卻液那欄量的不是「看到被改的訊號」。"
        "另外 4 個方法裡 3 個低於 0.5（論文 0.36、0.38、0.31），"
        "Moriano22 的 0.66 在 180 格裡從 0.00 到 1.00；這類只有 1 段錄製、攻擊約 4 秒。"
        "第 3 節因此多列「4 類平均（不含冷卻液）」當敏感度，結論不變。",
        "",
    ]
    ce = res.get("coolant_4e7")
    if ce:
        md += ["## 7. 把 0x4e7 加回去，只重跑冷卻液那段（不是論文的設定）", ""]
        md += [
            "前處理＝B 再加回 0x4e7（訓練和測試都加，訓練矩陣重算）；其他照舊，180 格。",
            "",
            "| 方法 | B（看不到 0x4e7） | B＋0x4e7 | 差 | B＋0x4e7 的最小–最大 |",
            "|---|---|---|---|---|",
        ]
        for m, name in METHODS.items():
            b, e = ce["methods"][m]["hz100"], ce["methods"][m]["hz100_4e7"]
            md.append(
                f"| {name} | {b['mean']:.3f} | {e['mean']:.3f} | {e['mean'] - b['mean']:+.3f} "
                f"| {e['min']:.2f}–{e['max']:.2f} |"
            )
        bb = max(ce["methods"][m]["hz100"]["mean"] for m in METHODS)
        be = max(ce["methods"][m]["hz100_4e7"]["mean"] for m in METHODS)
        md.append(f"| 4 個方法挑最好的 | {bb:.3f} | {be:.3f} | {be - bb:+.3f} | — |")
        tl = [
            f"{label}{ms([r['max_engine'] for r in rows])}"
            for label, rows in res["teachers"].items()
            if rows
        ]
        md += ["", "對照：冷卻液那欄，" + "；".join(tl) + "。", ""]
        vis = ce["visible"]
        md += [
            "被改的訊號（攻擊中固定在 255）在窗口裡有變動、他們的方法才看得到的比例"
            "（同一個 ω 對所有 δ 平均）：",
            "",
            "| ω（樣本，100 Hz） | " + " | ".join(str(w) for w in WS) + " | 180 格平均 |",
            "|---|" + "---|" * (len(WS) + 1),
        ]
        for k, zh in (("attack", "攻擊窗口"), ("normal", "正常窗口")):
            by_w = [
                np.mean([v[k] for key, v in vis.items() if int(key.split("-")[0]) == w]) for w in WS
            ]
            md.append(
                f"| {zh} | "
                + " | ".join(f"{x:.0%}" for x in by_w)
                + f" | {np.mean([v[k] for v in vis.values()]):.0%} |"
            )
        md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    main(*sys.argv[1:])
