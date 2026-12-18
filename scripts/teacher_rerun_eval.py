"""2.2-17：用現在的老師重做重要實驗的分析（事前登記 docs/steps/2.2-17-current-teacher-rerun.md）。

只讀主機打好的逐報文分數，在筆電用 CPU 算，不重新打分、不挑設定。
- 窗口分數：128 條窗口裡最高 5 條的平均（screen.window_scores）；門檻＝各老師自己的校準集 q99。
- E1：現在的老師 3 個種子的測試成績；跟較早的老師（各 3 種子）比，bootstrap 2,000 次
  （正常窗以錄製為單位重抽、攻擊窗在每類內重抽）。
- E2：Moriano 2026、Koltai 2026、Blevins 2021 照 scripts/teacher_road_lit_eval.py；
  CAN-ODTL 2023 照登記的近似規則（100 ms 格子、門檻用校準集 q99.9）。
- E3：每個攻擊檔的窗口對同一個老師的 1,000 個測試正常窗算 AUROC，照公開／驗證／測試分組。
- E4、E5：拿掉間隔、從零訓練的老師，開發集、測試集和 Moriano 規則。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
        python scripts/teacher_rerun_eval.py <ROAD> <快取> <runs> <輸出> [--only e1,e2,...]
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from canfl.teacher import road, screen

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lit = _module("teacher_road_lit_eval")
allfiles = _module("teacher_road_v2_allfiles")

GROUPS = {
    "current": [
        "scr-data-ep3-s0-20261127",
        "scr-data-ep3-s1-confirm-20261129",
        "scr-data-ep3-s2-confirm-20261129",
    ],
    "nogap": [f"scr-data-ep3-nogap-s{s}-20261203" for s in range(3)],
    "scratch": [f"scr-data-ep3-scratch-s{s}-20261203" for s in range(3)],
    "data15": [f"scr-data-s{s}" for s in range(3)],
    "base": [f"scr-base-s{s}" for s in range(3)],
}
LABEL = {
    "current": "現在的老師（3 epochs）",
    "nogap": "拿掉間隔（ib，3 epochs）",
    "scratch": "從零訓練（3 epochs）",
    "data15": "全部公開資料（1.5 epochs）",
    "base": "v2 基線老師（9,831 窗）",
}
INJ = [
    "correlated_signal",
    "max_engine_coolant_temp",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
]
MASQ = ["masq_" + k for k in INJ]
B = 2000
SEED = 20261203

# CAN-ODTL Table II（p.7）CAN-ODTL 那一列：(macro-F1, 誤報率, 漏報率)，百分比
ODTL_PAPER = {
    "fuzzing": (100.0, 0.0, 0.0),
    "max_speedometer": (100.0, 0.0, 0.0),
    "masq_max_speedometer": (100.0, 0.0, 0.0),
    "reverse_light_on": (99.8, 0.1, 0.0),
    "masq_reverse_light_on": (99.9, 0.0, 0.0),
    "reverse_light_off": (100.0, 0.0, 0.0),
    "masq_reverse_light_off": (100.0, 0.0, 0.0),
}


def cls_of(rec: str) -> str:
    base = rec.split("_attack")[0]
    return ("masq_" + base) if rec.endswith("_masquerade") else base


# ---------- 讀分數 ----------


def load_set(run_dir: Path, key: str):
    """回傳 (nll, idx, label, rec)；同一個 key 可能在不同的檔（舊流程、2.3-0、這次補打）。"""
    if key == "test" and (run_dir / "msgscores-ep3-test-part0.npz").exists():
        parts = [np.load(run_dir / f"msgscores-ep3-test-part{i}.npz") for i in range(3)]
        cat = lambda k: np.concatenate([p[f"test_{k}"] for p in parts])  # noqa: E731
        return cat("nll"), cat("idx"), cat("label"), cat("rec").astype(str)
    for f in (
        "msgscores-final.npz",
        "msgscores-rerun-test-20261203.npz",
        "msgscores-road-student-confirmation-20261129.npz",
        "msgscores-dev.npz",
    ):
        p = run_dir / f
        if p.exists():
            z = np.load(p)
            if f"{key}_nll" in z.files:
                return (
                    z[f"{key}_nll"],
                    z[f"{key}_idx"],
                    z[f"{key}_label"],
                    z[f"{key}_rec"].astype(str),
                )
    raise FileNotFoundError(f"{run_dir.name}: 沒有 {key} 的分數")


def auc(neg, pos):
    n = np.sort(neg)
    lo = np.searchsorted(n, pos, "left")
    hi = np.searchsorted(n, pos, "right")
    return float(np.mean(lo + 0.5 * (hi - lo)) / len(n))


def at_thr(neg, pos, thr):
    tp, fp = int((pos > thr).sum()), int((neg > thr).sum())
    fn, tn = len(pos) - tp, len(neg) - fp
    rec = tp / len(pos)
    prec = tp / (tp + fp) if tp + fp else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tpr": rec,
        "fpr": fp / len(neg),
        "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "bacc": (rec + 1 - fp / len(neg)) / 2,
    }


class Model:
    def __init__(self, runs: Path, name: str):
        self.name = name
        d = runs / name
        cal = load_set(d, "cal")
        self.thr = float(np.percentile(screen.window_scores(cal[0]), 99))
        self.cal_nll, self.cal_idx = cal[0], cal[1]
        self.sets = {}
        for key in ("dev", "test"):
            nll, idx, lab, rec = load_set(d, key)
            self.sets[key] = {"s": screen.window_scores(nll), "idx": idx, "lab": lab, "rec": rec}
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.cfg = {k: cfg.get(k) for k in ("fields", "scratch", "epochs", "seed", "commit", "gpu")}
        tj = d / "train.json"
        if tj.exists():
            t = json.loads(tj.read_text(encoding="utf-8"))
            self.cfg |= {k: t.get(k) for k in ("best_val", "updates", "stopped_by_time")}


def split_index(m: Model, key: str):
    x = m.sets[key]
    normal = np.flatnonzero(x["lab"] == 0)
    by_rec = {r: normal[x["rec"][normal] == r] for r in np.unique(x["rec"][normal])}
    by_cls = {}
    for i in np.flatnonzero(x["lab"] > 0):
        by_cls.setdefault(cls_of(x["rec"][i]), []).append(i)
    return normal, by_rec, {k: np.array(v) for k, v in sorted(by_cls.items())}


def metrics(s, thr, neg_i, cls_i, detail=False):
    neg = s[neg_i]
    pos = s[np.concatenate(list(cls_i.values()))]
    per = {k: auc(neg, s[v]) for k, v in cls_i.items()}
    out = {
        "pooled_auc": auc(neg, pos),
        "macro_auc": float(np.mean(list(per.values()))),
        "inj5_auc": float(np.mean([per[k] for k in INJ if k in per])),
        "masq5_auc": float(np.mean([per[k] for k in MASQ if k in per])),
        "tpr_at_1pct_fpr": float((pos > np.percentile(neg, 99)).mean()),
    } | at_thr(neg, pos, thr)
    if detail:
        out["per_class"] = {
            k: {"n": len(v), "auc": per[k], "tpr": float((s[v] > thr).mean())}
            for k, v in cls_i.items()
        }
    return out


# ---------- E1、E4、E5：開發集、測試集 ----------


def windows_part(models: dict, out: dict):
    ref = next(iter(models.values()))
    for key in ("dev", "test"):
        for m in models.values():
            assert (m.sets[key]["idx"] == ref.sets[key]["idx"]).all(), (m.name, key)
    res = {"threshold_rule": "各老師自己的校準集 8,334 窗 q99"}
    for key in ("dev", "test"):
        normal, by_rec, by_cls = split_index(ref, key)
        res[key] = {
            "n_normal": len(normal),
            "n_attack": int(sum(map(len, by_cls.values()))),
            "classes": {k: len(v) for k, v in by_cls.items()},
            "models": {},
        }
        for name, m in models.items():
            res[key]["models"][name] = metrics(m.sets[key]["s"], m.thr, normal, by_cls, True) | {
                "threshold": m.thr
            }
    res["config"] = {n: m.cfg for n, m in models.items()}
    res["bootstrap"] = bootstrap(models, ref)
    out["windows"] = res


def bootstrap(models, ref):
    """測試集；正常窗以錄製為單位重抽，攻擊窗在每類內重抽。比的是 3 種子的平均，和同種子配對。"""
    normal, by_rec, by_cls = split_index(ref, "test")
    keys = ["pooled_auc", "macro_auc", "inj5_auc", "masq5_auc", "tpr", "fpr", "mcc", "f1"]
    rng = np.random.default_rng(SEED)
    recs = list(by_rec)
    draws = {n: {k: [] for k in keys} for n in models}
    for _ in range(B):
        neg_i = np.concatenate([by_rec[recs[j]] for j in rng.integers(0, len(recs), len(recs))])
        cls_i = {k: v[rng.integers(0, len(v), len(v))] for k, v in by_cls.items()}
        for n, m in models.items():
            r = metrics(m.sets["test"]["s"], m.thr, neg_i, cls_i)
            for k in keys:
                draws[n][k].append(r[k])
    draws = {n: {k: np.array(v) for k, v in d.items()} for n, d in draws.items()}
    point = {n: metrics(m.sets["test"]["s"], m.thr, normal, by_cls) for n, m in models.items()}

    def summ(d, p):
        return {
            "diff": float(p),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_gt0": float((d > 0).mean()),
        }

    out = {"draws": B, "seed": SEED, "group_mean": {}, "paired_same_seed": {}}
    have = {g: [n for n in ns if n in models] for g, ns in GROUPS.items()}
    for g in ("data15", "base", "nogap", "scratch"):
        if len(have[g]) != 3:
            continue
        out["group_mean"][f"current-{g}"] = {
            k: summ(
                np.mean([draws[n][k] for n in have["current"]], 0)
                - np.mean([draws[n][k] for n in have[g]], 0),
                np.mean([point[n][k] for n in have["current"]])
                - np.mean([point[n][k] for n in have[g]]),
            )
            for k in keys
        }
    for g in ("nogap", "scratch"):
        for s, (a, b) in enumerate(zip(GROUPS["current"], GROUPS[g], strict=False)):
            if a in models and b in models:
                out["paired_same_seed"][f"{g}-s{s}"] = {
                    k: summ(draws[a][k] - draws[b][k], point[a][k] - point[b][k]) for k in keys
                }
    return out


# ---------- E2、E3：整段錄製 ----------


def load_caps(segs, meta, run_dir: Path):
    d = lit.Data.__new__(lit.Data)
    d.meta, d.caps = meta, {}
    for s in segs:
        f = run_dir / "capture-nll" / f"{s.name.replace('#', '_')}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        assert len(z["nll"]) == len(s.frames), f
        name = s.name.split("#")[0]
        d.caps[name] = {
            "frames": s.frames,
            "nll": z["nll"],
            "native": lit.native_scores(z["nll"]),
            "interval": meta[name]["injection_interval"],
            "kind": s.kind,
            "injected_saved": z["injected"],
        }
        assert (z["injected"] == s.frames.injected).all(), f
    return d


def bins_100ms(ts, score, label=None, width=0.1):
    """從第一條報文起切 width 秒的格子，去掉最後一個不完整的格子；格子分數取最大值。"""
    b = np.floor((ts - ts[0]) / width).astype(np.int64)
    starts = np.r_[0, np.nonzero(np.diff(b))[0] + 1]
    s = np.maximum.reduceat(score, starts)[:-1]
    if label is None:
        return s
    return s, np.maximum.reduceat(label.astype(np.int8), starts)[:-1].astype(bool)


def odtl_benign(m: Model, segs, wins):
    """校準集窗口接成連續段落（同一段、起點差 128），切 100 ms 格子。"""
    sc = screen.window_scores(m.cal_nll)
    seg, start = wins["seg"][m.cal_idx], wins["start"][m.cal_idx]
    order = np.lexsort((start, seg))
    out, run = [], [order[0]]
    for i in order[1:]:
        j = run[-1]
        if seg[i] == seg[j] and start[i] == start[j] + 128:
            run.append(i)
        else:
            out.append(run)
            run = [i]
    out.append(run)
    allb = []
    for r in out:
        f = segs[int(seg[r[0]])].frames
        ts = f.ts[int(start[r[0]]) : int(start[r[-1]]) + 128]
        x = np.repeat(sc[r], 128)
        assert len(ts) == len(x)
        allb.append(bins_100ms(ts, x))
    allb = np.concatenate(allb)
    return allb, len(out)


def odtl(d, m: Model, segs, wins):
    benign, runs = odtl_benign(m, segs, wins)
    thr = {"q99.9": float(np.percentile(benign, 99.9)), "q99": float(np.percentile(benign, 99))}
    per_file, per_cls = {}, {}
    for name, c in sorted(d.caps.items()):
        if c["kind"] not in ODTL_PAPER:
            continue
        s, y = bins_100ms(c["frames"].ts, c["native"].astype(np.float64), c["frames"].injected)
        r = {"bins": len(y), "attack_bins": int(y.sum()), "auc": float(roc_auc_score(y, s))}
        for q, t in thr.items():
            p = s > t
            tp, fp = int((p & y).sum()), int((p & ~y).sum())
            fn, tn = int((~p & y).sum()), int((~p & ~y).sum())
            f1a = 2 * tp / max(2 * tp + fp + fn, 1)
            f1b = 2 * tn / max(2 * tn + fn + fp, 1)
            r[q] = {
                "macro_f1": (f1a + f1b) / 2,
                "fpr": fp / max(fp + tn, 1),
                "fnr": fn / max(tp + fn, 1),
            }
        per_file[name] = r
        per_cls.setdefault(c["kind"], []).append(r)
    by_cls = {}
    for k, rs in per_cls.items():
        by_cls[k] = {
            "files": len(rs),
            "auc": float(np.mean([r["auc"] for r in rs])),
            "paper_f1_fp_fn": ODTL_PAPER[k],
        }
        for q in thr:
            by_cls[k][q] = {
                x: float(np.mean([r[q][x] for r in rs])) for x in ("macro_f1", "fpr", "fnr")
            }
    return {
        "rule": "近似：100 ms 格子、格子分數＝格內各報文所屬 128 條窗口分數的最大值、"
        "有一條注入報文就算攻擊格、門檻用校準集 100 ms 格子的分位數",
        "benign_bins": int(len(benign)),
        "benign_runs": runs,
        "threshold": thr,
        "by_class": by_cls,
        "per_file": per_file,
    }


def all_files(d, m: Model, part):
    neg = m.sets["test"]["s"][m.sets["test"]["lab"] == 0]
    per_file, by_kind = {}, {}
    for name, c in sorted(d.caps.items()):
        s, y = allfiles.windows(c["nll"], c["frames"].injected)
        if not y.any():
            continue
        kind = c["kind"]
        file = name[: -len("_masquerade")] if name.endswith("_masquerade") else name
        r = {
            "kind": kind,
            "part": part[file],
            "attack_windows": int(y.sum()),
            "auc": auc(neg, s[y]),
            "tpr": float((s[y] > m.thr).mean()),
        }
        per_file[name] = r
        by_kind.setdefault(kind, []).append(r)
    kinds = {}
    for k, rs in sorted(by_kind.items()):
        a = [r["auc"] for r in rs]
        kinds[k] = {
            "files": len(rs),
            "auc_mean": float(np.mean(a)),
            "auc_min": float(min(a)),
            "auc_max": float(max(a)),
            "tpr_mean": float(np.mean([r["tpr"] for r in rs])),
            "by_part": {r["part"]: r["auc"] for r in rs},
        }
    parts = {}
    for p in ("public", "val", "test"):
        a = [r["auc"] for r in per_file.values() if r["part"] == p]
        parts[p] = {"files": len(a), "auc_mean": float(np.mean(a)) if a else None}
    return {
        "normal_windows": int(len(neg)),
        "threshold": m.thr,
        "by_kind": kinds,
        "by_part": parts,
        "per_file": per_file,
    }


def captures_part(models, runs, raw, cache, out):
    t0 = time.time()
    segs = road.load_segments(Path(raw), cache=Path(cache))
    root = Path(raw) / "road" if (Path(raw) / "road").is_dir() else Path(raw)
    meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    blocks = road.make_blocks(segs, seed=0, scheme="v2")
    wins = road.make_windows(segs, blocks, 128)
    part = json.loads(
        (REPO / "results/teacher-road-v2/split-stats.json").read_text(encoding="utf-8")
    )["v2"]["attack_files"]
    print(f"segments loaded {time.time() - t0:.0f} s", flush=True)
    res = {}
    for name, m in models.items():
        run_dir = Path(runs) / name
        if not (run_dir / "capture-nll").is_dir():
            continue
        # 校準窗口的標籤要跟切分對得上（確認 wins 跟主機上的一樣）
        assert (wins["label"][m.cal_idx] == 0).all()
        assert (wins["part"][m.cal_idx] == "val").all()
        d = load_caps(segs, meta, run_dir)
        n_inj = len(lit.injection_caps(d))
        r = {
            "recordings": len(d.caps),
            "moriano": {"max": lit.moriano(d, "max"), "mean": lit.moriano(d, "mean")},
        }
        if n_inj == 16:
            r["koltai"] = {"max": lit.koltai(d, "max", m.thr)}
            r["blevins"] = lit.blevins(d)
            r["odtl"] = odtl(d, m, segs, wins)
            r["allfiles"] = all_files(d, m, part)
        res[name] = r
        print(
            name,
            len(d.caps),
            "recordings",
            round(r["moriano"]["max"]["mean_over_categories"], 4),
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    out["captures"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--only", default="windows,captures")
    a = ap.parse_args()
    runs = Path(a.runs)
    models = {}
    for _g, names in GROUPS.items():
        for n in names:
            try:
                models[n] = Model(runs, n)
            except FileNotFoundError as e:
                print("略過", e)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in a.only.split(","):
        out = {
            "preregistration": "docs/steps/2.2-17-current-teacher-rerun.md",
            "groups": {g: [n for n in ns if n in models] for g, ns in GROUPS.items()},
            "labels": LABEL,
        }
        if part == "windows":
            windows_part(models, out)
        elif part == "captures":
            captures_part(models, runs, a.raw, a.cache, out)
        (out_dir / f"{part}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print("wrote", out_dir / f"{part}.json")


if __name__ == "__main__":
    main()
