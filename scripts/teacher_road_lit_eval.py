"""2.2-11 L3：照 Moriano、Koltai、Blevins 的評估方式算老師的分數（D40）。

輸入是 `run capture` 存的每條報文分數（`runs/<名稱>/capture-nll/*.npz`），在筆電只用 CPU 算。
各篇的規則照代理從論文和程式抽出來的（`docs/steps/2.2-11-literature-comparison.md`）：

- Moriano JISA 2026：13 個偽裝錄製；100 Hz 時間軸上的窗口 ω=0.5–4 秒、位移 δ=0.1 秒到 ω（180 組）；
  窗口跟 injection_interval 重疊就算攻擊；每段錄製各自算 AUC，同類平均，再對 180 組取平均等統計。
- Koltai 2026（流量類方法那幾列）：16 個注入錄製照檔名排序、每段從 0 起算、中間隔 1 秒接起來；
  注入時段內所有報文都算攻擊（他們程式的實際行為）；1 秒窗口有一條攻擊就算攻擊，跨檔的窗口不用；
  全部合起來算 AUC，門檻取測試集最佳 F1，報 bACC、F1、MCC。
- Blevins 2021：16 個注入錄製逐條；只留 ID ≤ 0x700，去掉每檔第一條、最後一條和每個 ID 的第一條；
  注入時段內、被攻擊 ID 的報文都算攻擊（Fuzzing：時段內、資料全 FF）；
  全部合起來算 AUC-PR 和最佳 F1。

我們的分數（事先定好的規則）：每 128 條一個窗口分數（窗口裡分數最高 5 條的平均）；論文的窗口比較長時
取裡面小窗口分數的最大值（平均只當敏感度）；逐條評估直接用每條報文的分數。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
        python scripts/teacher_road_lit_eval.py <ROAD 原始檔> <快取> <runs 目錄> <輸出目錄> 名稱…
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from canfl.teacher import capture, road

WIN = 128
TOP = 5
CATS = {
    "correlated_signal": "correlated",
    "max_engine_coolant_temp": "max_engine",
    "max_speedometer": "max_speedo",
    "reverse_light_off": "light_off",
    "reverse_light_on": "light_on",
}
# Moriano Table 2（p.15）：每類最好的方法的 180 組平均（μ），和它在 180 組裡的最大值
MORIANO_BEST = {
    "correlated": ("MatCorr-Correlation", 0.71, 0.88),
    "max_engine": ("Moriano22", 0.66, 1.00),
    "max_speedo": ("Ganesan17", 0.64, 0.74),
    "light_off": ("MatCorr-Distribution", 0.68, 0.76),
    "light_on": ("Moriano22", 0.59, 0.69),
}


def native_scores(nll: np.ndarray) -> np.ndarray:
    """每條報文換成它所屬 128 條窗口的分數（前 5 條平均），切法跟 capture.tile 一樣。"""
    starts = capture.tile(len(nll), WIN)
    out = np.full(len(nll), np.nan, np.float32)
    for st in starts[::-1]:  # 重疊的部分用前面那個窗口（跟 capture.assemble 一致）
        w = nll[st : st + WIN]
        out[st : st + WIN] = np.sort(np.nan_to_num(w, nan=-np.inf))[-TOP:].mean()
    return out


class RangeMax:
    """稀疏表：任意區間 x[lo:hi] 的最大值 O(1)（窗口會重疊，不能用 reduceat）。"""

    def __init__(self, x: np.ndarray):
        self.t = [np.asarray(x, np.float64)]
        k = 1
        while 2 * k <= len(x):
            prev = self.t[-1]
            self.t.append(np.maximum(prev[:-k], prev[k:]))
            k *= 2

    def __call__(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        out = np.full(len(lo), np.nan)
        ok = hi > lo
        n = hi[ok] - lo[ok]
        j = np.floor(np.log2(n)).astype(np.int64)
        res = np.empty(len(n))
        for lv in np.unique(j):
            m = j == lv
            a, b = lo[ok][m], hi[ok][m] - (1 << int(lv))
            res[m] = np.maximum(self.t[lv][a], self.t[lv][b])
        out[ok] = res
        return out


def range_reduce(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, how: str, rmax=None):
    """x[lo:hi] 的最大值或平均（報文加權），空的給 NaN。"""
    if how == "max":
        return (rmax or RangeMax(x))(lo, hi)
    out = np.full(len(lo), np.nan)
    ok = hi > lo
    c = np.r_[0, np.cumsum(x, dtype=np.float64)]
    out[ok] = (c[hi[ok]] - c[lo[ok]]) / (hi[ok] - lo[ok])
    return out


def best_f1(y: np.ndarray, s: np.ndarray) -> dict:
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1]))
    return at_threshold(y, s, float(t[i]))


def at_threshold(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {
        "threshold": thr,
        "bacc": (tpr + tnr) / 2,
        "f1": f1,
        "mcc": float(mcc),
        "precision": prec,
        "recall": tpr,
        "fpr": 1 - tnr,
    }


class Data:
    """一個老師在 29 個攻擊錄製上的分數，加上報文的時間、ID、資料和中繼資料。"""

    def __init__(self, raw: Path, cache: Path, run_dir: Path):
        segs = road.load_segments(raw, cache=cache)
        root = raw / "road" if (raw / "road").is_dir() else raw
        meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.caps = {}
        for s in segs:
            f = run_dir / "capture-nll" / f"{s.name.replace('#', '_')}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if len(z["nll"]) != len(s.frames):
                raise SystemExit(f"{f} 長度跟錄製不合")
            name = s.name.split("#")[0]
            if s.name.split("#")[1] != "0":
                raise SystemExit(f"{s.name}：攻擊錄製應該只有一段")
            self.caps[name] = {
                "frames": s.frames,
                "nll": z["nll"],
                "native": native_scores(z["nll"]),
                "interval": meta[name]["injection_interval"],
                "kind": s.kind,
            }


def moriano_windows(T: float, a: float, b: float, w: int, dl: int):
    """Moriano 的窗口（秒）和標籤：長度 w、位移 dl 個 100 Hz 樣本，照他們程式的切法和判定條件。"""
    ws = np.arange(0, T, dl / 100)
    we = ws + w / 100
    keep = we < T
    # 程式：結尾在最後一個時間點之前的窗口，再加一個截斷的最後窗口
    if (~keep).any():
        keep[np.argmax(~keep)] = True
        we = np.minimum(we, T)
    ws, we = ws[keep], we[keep]
    lab = ((ws < a) & (a < we)) | ((a < ws) & (we < b)) | ((ws < b) & (b < we))
    return ws, we, lab


def moriano(d: Data, how: str = "max") -> dict:
    """偽裝錄製，180 組 (ω, δ)，每段錄製各自算 AUC，同類平均，再對 180 組做統計。"""
    grid = [(w, dl) for w in range(50, 401, 50) for dl in range(10, w + 1, 10)]
    per_cat: dict[str, list[np.ndarray]] = {c: [] for c in CATS.values()}
    per_cap = {}
    for name, c in sorted(d.caps.items()):
        if not c["kind"].startswith("masq_"):
            continue
        t = c["frames"].ts - c["frames"].ts[0]
        T = t[-1]
        a, b = c["interval"]
        x = c["native"].astype(np.float64)
        rmax = RangeMax(x)
        aucs = np.full(len(grid), np.nan)
        for g, (w, dl) in enumerate(grid):
            ws, we, lab = moriano_windows(T, a, b, w, dl)
            lo = np.searchsorted(t, ws, "left")
            hi = np.searchsorted(t, we, "right")
            s = range_reduce(x, lo, hi, how, rmax)
            ok = ~np.isnan(s)
            if lab[ok].min() != lab[ok].max():
                aucs[g] = roc_auc_score(lab[ok], s[ok])
        cat = CATS[c["kind"][len("masq_") :]]
        per_cat[cat].append(aucs)
        per_cap[name] = float(np.nanmean(aucs))
    out = {"grid": len(grid), "aggregate": how, "per_capture_mean": per_cap, "by_category": {}}
    for cat, rows in per_cat.items():
        m = np.nanmean(np.stack(rows), 0)
        i, j = int(np.nanargmin(m)), int(np.nanargmax(m))
        out["by_category"][cat] = {
            "n_captures": len(rows),
            "mean": float(np.nanmean(m)),
            "std": float(np.nanstd(m)),
            "median": float(np.nanmedian(m)),
            "min": float(m[i]),
            "min_at": grid[i],
            "max": float(m[j]),
            "max_at": grid[j],
            "paper_best": MORIANO_BEST[cat],
        }
    cats = out["by_category"].values()
    out["mean_over_categories"] = float(np.mean([v["mean"] for v in cats]))
    return out


def injection_caps(d: Data) -> list[str]:
    return sorted(n for n, c in d.caps.items() if not c["kind"].startswith("masq_"))


def koltai(d: Data, how: str = "max", thr_native: float | None = None) -> dict:
    """16 個注入錄製接起來，1 秒窗口，注入時段內都算攻擊，合起來算，門檻取測試集最佳 F1。"""
    ts, lab_time, lab_ours, native, nll, fid = [], [], [], [], [], []
    off = 0.0
    for k, name in enumerate(injection_caps(d)):
        c = d.caps[name]
        t = c["frames"].ts - c["frames"].ts[0]
        a, b = c["interval"]
        ts.append(t + off)
        lab_time.append((t >= a) & (t <= b))
        lab_ours.append(c["frames"].injected)
        native.append(c["native"])
        nll.append(c["nll"])
        fid.append(np.full(len(t), k))
        off = off + t[-1] + 1.0
    ts, fid = np.concatenate(ts), np.concatenate(fid)
    lab_time, lab_ours = np.concatenate(lab_time), np.concatenate(lab_ours)
    native, nll = np.concatenate(native).astype(np.float64), np.concatenate(nll)
    out = {"frames": int(len(ts)), "attack_frames_time_label": int(lab_time.sum())}
    for size in (1.0, 0.5):
        b = np.floor(ts / size).astype(np.int64)
        starts = np.r_[0, np.nonzero(np.diff(b))[0] + 1]
        ends = np.r_[starts[1:], len(b)]
        same = fid[starts] == fid[ends - 1]  # 跨檔的窗口不用
        # 1 秒窗口彼此相接、不重疊，reduceat 對全部窗口算完再挑掉跨檔的
        s_all = (
            np.maximum.reduceat(native, starts)
            if how == "max"
            else np.add.reduceat(native, starts) / (ends - starts)
        )
        s = s_all[same]
        for lab_name, lab in (("time_label", lab_time), ("our_label", lab_ours)):
            y = np.maximum.reduceat(lab.astype(np.int8), starts)[same]
            r = {"windows": int(len(y)), "attack_windows": int(y.sum())}
            r["auc"] = float(roc_auc_score(y, s))
            r["best_f1"] = best_f1(y, s)
            if thr_native is not None and how == "max":
                r["val_p99"] = at_threshold(y, s, thr_native)
            out[f"window_{size}s_{lab_name}"] = r
    for lab_name, lab in (("time_label", lab_time), ("our_label", lab_ours)):
        ok = ~np.isnan(nll)
        y, s = lab[ok].astype(np.int8), nll[ok].astype(np.float64)
        out[f"message_{lab_name}"] = {"auc": float(roc_auc_score(y, s)), "best_f1": best_f1(y, s)}
    return out


def blevins(d: Data) -> dict:
    """16 個注入錄製逐條，照他們程式的篩選和標籤；AUC-PR（梯形）、平均精確度、最佳 F1。"""
    ys, ys_ours, ss = [], [], []
    n_all = 0
    for name in injection_caps(d):
        c = d.caps[name]
        f = c["frames"]
        n_all += len(f)
        t = f.ts - f.ts.min()
        keep = np.zeros(len(f), bool)
        keep[1:-1] = True  # 去掉每檔第一條、最後一條（skiprows=1、skipfooter=1）
        keep &= f.can_id <= 0x700
        # 每個 ID 的第一條（在上面的篩選之後）沒有間隔，去掉
        idx = np.nonzero(keep)[0]
        _, first = np.unique(f.can_id[idx], return_index=True)
        keep[idx[first]] = False
        a, b = c["interval"]
        inside = (t >= a) & (t <= b)
        if c["kind"] == "fuzzing":
            lab = inside & (f.data == 0xFF).all(1)
        else:
            lab = inside & (f.can_id == int(d.meta[name]["injection_id"], 16))
        ys.append(lab[keep])
        ys_ours.append(f.injected[keep])
        ss.append(c["nll"][keep])
    y, y2, s = np.concatenate(ys), np.concatenate(ys_ours), np.concatenate(ss).astype(np.float64)
    ok = ~np.isnan(s)
    out = {"frames_total": n_all, "frames": int(ok.sum()), "attack_frames": int(y[ok].sum())}
    for lab_name, lab in (("their_label", y), ("our_label", y2)):
        yy, sv = lab[ok].astype(np.int8), s[ok]
        p, r, _ = precision_recall_curve(yy, sv)
        out[lab_name] = {
            "positives": int(yy.sum()),
            "auc_pr_trapezoid": float(auc(r, p)),
            "average_precision": float(average_precision_score(yy, sv)),
            "auc_roc": float(roc_auc_score(yy, sv)),
            "best_f1": best_f1(yy, sv),
        }
    return out


def main(raw, cache, runs, outdir, *names):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        run_dir = Path(runs) / name
        d = Data(Path(raw), Path(cache), run_dir)
        print(name, len(d.caps), "recordings")
        thr = None
        m = run_dir / "metrics.json"
        if m.exists():
            thr = json.loads(m.read_text(encoding="utf-8"))["top5"]["threshold"]
        res = {
            "name": name,
            "rules": "docs/steps/2.2-11-literature-comparison.md",
            "moriano": {"max": moriano(d, "max"), "mean": moriano(d, "mean")},
            "koltai": {"max": koltai(d, "max", thr), "mean": koltai(d, "mean")},
            "blevins": blevins(d),
        }
        (outdir / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        mo = res["moriano"]["max"]
        print(
            " moriano",
            round(mo["mean_over_categories"], 3),
            {k: round(v["mean"], 3) for k, v in mo["by_category"].items()},
        )
        ko = res["koltai"]["max"]["window_1.0s_time_label"]
        print(" koltai 1s", ko["windows"], ko["attack_windows"], round(ko["auc"], 3), ko["best_f1"])
        bl = res["blevins"]
        print(" blevins", bl["frames"], bl["attack_frames"], bl["their_label"]["auc_pr_trapezoid"])


if __name__ == "__main__":
    main(*sys.argv[1:])
