"""2.2-19 老師的補充實驗：分析（事前登記：docs/steps/2.2-19-teacher-supplementary.md）。

結果出來前寫好。只讀主機打好的逐報文分數，在筆電用 CPU 算。
- 實驗一 聚合方式：G0～G3，校準集按 15 秒塊分兩半（A 半算每個 ID 的平均和標準差、B 半定門檻）；
  只用開發集和人工攻擊挑，挑完才看測試集。
- 實驗二 輸入消融、實驗四 LSTM：測試集，3 種子平均的差，bootstrap 2,000 次（正常窗以錄製為單位、
  攻擊窗在每類內重抽）。
- 實驗三 窗口長度：64、128、256 條，只報。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
        python scripts/teacher_supp_20261206.py <ROAD 原始檔> <快取> <runs> <輸出> [--only g,i,w]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from canfl.teacher import road, screen

HERE = Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")

CUR = ev.GROUPS["current"]
ARMS = {
    "nogap": ev.GROUPS["nogap"],  # 2.2-17 E4，不重練
    "nobytes": [f"scr-data-ep3-nobytes-s{s}-20261206" for s in range(3)],
    "idonly": [f"scr-data-ep3-idonly-s{s}-20261206" for s in range(3)],
    "lstm": [f"lstm-fill-s{s}-20261206" for s in range(3)],
    "lstm30": [f"lstm-fill-ep30-s{s}-20261206" for s in range(3)],  # 登記補充：敏感度，只報
}
ARM_LABEL = {
    "nogap": "拿掉間隔",
    "nobytes": "拿掉位元組",
    "idonly": "只有 ID",
    "lstm": "LSTM 基線",
    "lstm30": "LSTM 練 30 epochs",
}
B, SEED = 2000, 20261206
COOLANT = ("max_engine_coolant_temp", "masq_max_engine_coolant_temp")
SIGMA0, MIN_ID_MSGS = 0.1, 50
GROUPS = ("G0", "G1", "G2", "G3")
GROUP_LABEL = {
    "G0": "原本（最高 5 條平均）",
    "G1": "加最高分（或規則）",
    "G2": "按 ID 標準化",
    "G3": "兩者合用",
}
WINS = (64, 128, 256)
K_SCALED = {64: 3, 128: 5, 256: 10}


# ---------- 共用 ----------


def summ(draws, point):
    d = np.asarray(draws)
    return {
        "diff": float(point),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
    }


def verdict_contrib(ci):
    if ci[0] > 0:
        return "有貢獻"
    return "拿掉反而較好" if ci[1] < 0 else "看不出貢獻"


def verdict_lstm(ci):
    if ci[0] > 0:
        return "ModernBERT 較好"
    return "LSTM 較好" if ci[1] < 0 else "差不多"


def classes_of(lab, rec):
    out = {}
    for i in np.flatnonzero(lab > 0):
        out.setdefault(ev.cls_of(rec[i]), []).append(i)
    return {k: np.array(v) for k, v in sorted(out.items())}


def by_recording(lab, rec):
    normal = np.flatnonzero(lab == 0)
    return normal, {r: normal[rec[normal] == r] for r in np.unique(rec[normal])}


# ---------- 實驗二、四：輸入消融、LSTM ----------


def part_ablation(runs: Path) -> dict:
    names = {"current": CUR} | ARMS
    models = {n: ev.Model(runs, n) for ns in names.values() for n in ns}
    ref = models[CUR[0]]
    for m in models.values():
        for key in ("dev", "test"):
            assert (m.sets[key]["idx"] == ref.sets[key]["idx"]).all(), (m.name, key)
    t = ref.sets["test"]
    normal, by_rec = by_recording(t["lab"], t["rec"])
    by_cls = classes_of(t["lab"], t["rec"])
    point = {
        n: ev.metrics(m.sets["test"]["s"], m.thr, normal, by_cls, True) for n, m in models.items()
    }
    dev = ref.sets["dev"]
    dnorm, _ = by_recording(dev["lab"], dev["rec"])
    dcls = classes_of(dev["lab"], dev["rec"])
    dev_point = {n: ev.metrics(m.sets["dev"]["s"], m.thr, dnorm, dcls) for n, m in models.items()}
    keys = ["pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr"]
    rng = np.random.default_rng(SEED)
    recs = list(by_rec)
    draws = {n: {k: [] for k in keys} for n in models}
    for _ in range(B):
        neg_i = np.concatenate([by_rec[recs[j]] for j in rng.integers(0, len(recs), len(recs))])
        cls_i = {k: v[rng.integers(0, len(v), len(v))] for k, v in by_cls.items()}
        for n, m in models.items():
            r = ev.metrics(m.sets["test"]["s"], m.thr, neg_i, cls_i)
            for k in keys:
                draws[n][k].append(r[k])
    draws = {n: {k: np.array(v) for k, v in d.items()} for n, d in draws.items()}
    res = {"bootstrap": {"draws": B, "seed": SEED}, "arms": {}}
    for arm, ns in names.items():
        res["arms"][arm] = {
            "runs": ns,
            "test_mean": {k: float(np.mean([point[n][k] for n in ns])) for k in keys},
            "dev_mean": {k: float(np.mean([dev_point[n][k] for n in ns])) for k in keys},
            "per_seed": {
                n: point[n] | {"config": models[n].cfg, "threshold": models[n].thr} for n in ns
            },
        }
        if arm == "current":
            continue
        cmp_ = {
            k: summ(
                np.mean([draws[n][k] for n in CUR], 0) - np.mean([draws[n][k] for n in ns], 0),
                np.mean([point[n][k] for n in CUR]) - np.mean([point[n][k] for n in ns]),
            )
            for k in keys
        }
        ci = cmp_["pooled_auc"]["ci95"]
        res["arms"][arm]["current_minus_arm"] = cmp_
        res["arms"][arm]["verdict"] = (
            verdict_lstm(ci) if arm.startswith("lstm") else verdict_contrib(ci)
        )
        res["arms"][arm]["paired_same_seed"] = {
            f"s{s}": summ(
                draws[a]["pooled_auc"] - draws[b]["pooled_auc"],
                point[a]["pooled_auc"] - point[b]["pooled_auc"],
            )
            for s, (a, b) in enumerate(zip(CUR, ns, strict=True))
        }
    for n in ARMS["lstm"] + ARMS["lstm30"]:
        z = np.load(runs / n / "msgscores-final.npz")
        arm = "lstm30" if "ep30" in n else "lstm"
        res["arms"][arm]["per_seed"][n]["ms_per_window"] = float(z["test_sec_per_window"]) * 1000
        cfg = json.loads((runs / n / "config.json").read_text(encoding="utf-8"))
        res["arms"][arm]["per_seed"][n]["params"] = cfg["params"]
    return res


# ---------- 實驗三：窗口長度 ----------


def window_table(segs, w):
    return road.make_windows(segs, road.make_blocks(segs, seed=0, scheme="v2"), w)


def part_window(runs: Path, segs) -> dict:
    res = {"k_scaled": K_SCALED, "windows": {}}
    for w in WINS:
        wins = window_table(segs, w)
        rows = []
        for n in CUR:
            if w == 128:
                m = ev.Model(runs, n)
                cal_nll = m.cal_nll
                nll, idx, lab, rec = ev.load_set(runs / n, "test")
            else:
                z = np.load(runs / n / f"msgscores-win{w}.npz")
                cal_nll, nll, idx = z["cal_nll"], z["test_nll"], z["test_idx"]
                lab, rec = z["test_label"], z["test_rec"].astype(str)
            assert nll.shape[1] == w
            normal = np.flatnonzero(lab == 0)
            cls = classes_of(lab, rec)
            row = {
                "run": n,
                "n_test_normal": len(normal),
                "n_attack": {k: len(v) for k, v in cls.items()},
            }
            for tag, k in (("k5", 5), ("k_scaled", K_SCALED[w])):
                s = screen.window_scores(nll, k=k)
                thr = float(np.percentile(screen.window_scores(cal_nll, k=k), 99))
                r = ev.metrics(s, thr, normal, cls, True)
                row[tag] = {
                    kk: r[kk]
                    for kk in ("pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr")
                } | {
                    "threshold": thr,
                    "coolant": {c: r["per_class"][c] for c in COOLANT if c in cls},
                }
            if n == CUR[0]:
                dur = np.array(
                    [
                        segs[int(r_["seg"])].frames.ts[int(r_["start"]) + w - 1]
                        - segs[int(r_["seg"])].frames.ts[int(r_["start"])]
                        for r_ in wins[idx[normal]]
                    ]
                )
                row["median_ms"] = float(np.median(dur) * 1000)
            rows.append(row)
        mean = {
            tag: {
                k: float(np.mean([r[tag][k] for r in rows]))
                for k in ("pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr")
            }
            for tag in ("k5", "k_scaled")
        }
        res["windows"][w] = {"seeds": rows, "mean": mean, "median_ms": rows[0]["median_ms"]}
    best = {
        k: max(res["windows"][w]["mean"]["k5"][k] for w in WINS)
        for k in ("pooled_auc", "macro_auc")
    }
    ok = all(res["windows"][128]["mean"]["k5"][k] >= best[k] - 0.01 for k in best)
    res["rule"] = "128 條的整體 AUROC 和 macro 都在三者最好的 0.01 以內 → 合理"
    res["verdict"] = "128 條是合理的選擇" if ok else "128 條不是最好（見數字）"
    return res


# ---------- 實驗一：聚合方式 ----------


def message_ids(segs, wins, idx):
    return np.stack(
        [
            segs[int(r["seg"])].frames.can_id[int(r["start"]) : int(r["start"]) + 128]
            for r in wins[idx]
        ]
    ).astype(np.int64)


def cal_halves(segs, wins, blocks, cal_idx):
    """校準窗 → A 半或 B 半：同一段錄製的驗證塊照時間排，第 1、3、5…塊是 A。
    只有 1 個驗證塊的錄製（登記補充 12/06，結果出來前）：那一塊的校準窗照時間前半 A、後半 B。"""
    vb = [b for b in blocks if b["part"] == "val" and segs[b["seg"]].kind == "normal"]
    vb.sort(key=lambda b: (screen.recording(segs[b["seg"]].name), b["seg"], b["start"]))
    rank, seen = {}, {}
    for b in vb:
        r = screen.recording(segs[b["seg"]].name)
        rank[(b["seg"], b["start"])] = seen.get(r, 0)
        seen[r] = seen.get(r, 0) + 1
    starts = {}
    for b in vb:
        starts.setdefault(b["seg"], []).append(b["start"])
    starts = {k: np.array(sorted(v)) for k, v in starts.items()}
    rows = wins[cal_idx]
    blk = []
    for r in rows:
        st = starts[int(r["seg"])]
        blk.append((int(r["seg"]), int(st[np.searchsorted(st, int(r["start"]), "right") - 1])))
    a = np.array([rank[b] % 2 == 0 for b in blk])
    for i, b in enumerate(blk):
        if seen[screen.recording(segs[b[0]].name)] == 1:
            same = [j for j, c in enumerate(blk) if c == b]
            order = sorted(same, key=lambda j: int(rows[j]["start"]))
            a[i] = order.index(i) < len(order) / 2
    return a


class IdStats:
    def __init__(self, nll, ids):
        ok = ~np.isnan(nll)
        x, i = nll[ok], ids[ok]
        self.g = (float(x.mean()), float(x.std()))
        self.mu, self.sd = {}, {}
        for v in np.unique(i):
            xs = x[i == v]
            if len(xs) >= MIN_ID_MSGS:
                self.mu[int(v)], self.sd[int(v)] = float(xs.mean()), float(xs.std())

    def z(self, nll, ids):
        mu = np.vectorize(lambda v: self.mu.get(int(v), self.g[0]))(ids)
        sd = np.vectorize(lambda v: self.sd.get(int(v), self.g[1]))(ids)
        return (nll - mu) / np.sqrt(sd**2 + SIGMA0**2)


def row_max(x):
    m = np.where(np.isnan(x), -np.inf, x).max(1)
    return np.where(np.isfinite(m), m, np.nan)


def group_scores(raw, z, q):
    """q：B 半的 q99（top5_raw、max_raw、top5_z、max_z）；回傳 4 組的窗口分數。"""
    t5r, mxr = screen.window_scores(raw), row_max(raw)
    t5z, mxz = screen.window_scores(z), row_max(z)
    return {
        "G0": t5r,
        "G1": np.maximum(t5r / q["t5r"], mxr / q["mxr"]),
        "G2": t5z,
        "G3": np.maximum(t5z / q["t5z"], mxz / q["mxz"]),
    }


def part_aggregation(runs: Path, segs) -> dict:
    wins = window_table(segs, 128)
    blocks = road.make_blocks(segs, seed=0, scheme="v2")
    per_seed, ids_cache = [], {}

    def ids_of(idx):
        key = (len(idx), int(idx[0]), int(idx[-1]))
        if key not in ids_cache:
            ids_cache[key] = message_ids(segs, wins, idx)
        return ids_cache[key]

    for n in CUR:
        d = runs / n
        cal = ev.load_set(d, "cal")
        dev = ev.load_set(d, "dev")
        test = ev.load_set(d, "test")
        syn = np.load(d / "msgscores-syn.npz")
        half_a = cal_halves(segs, wins, blocks, cal[1])
        st = IdStats(cal[0][half_a], ids_of(cal[1])[half_a])
        zc = st.z(cal[0], ids_of(cal[1]))
        calb = ~half_a
        q = {
            "t5r": np.percentile(screen.window_scores(cal[0][calb]), 99),
            "mxr": np.percentile(row_max(cal[0][calb]), 99),
            "t5z": np.percentile(screen.window_scores(zc[calb]), 99),
            "mxz": np.percentile(row_max(zc[calb]), 99),
        }
        gc = group_scores(cal[0], zc, q)
        thr = {g: float(np.percentile(gc[g][calb], 99)) for g in GROUPS}

        def scores(nll, idx, st=st, q=q):
            return group_scores(nll, st.z(nll, ids_of(idx)), q)

        gd = scores(dev[0], dev[1])
        dnorm = np.flatnonzero(dev[2] == 0)
        dcls = classes_of(dev[2], dev[3])
        out = {
            "run": n,
            "cal_a": int(half_a.sum()),
            "cal_b": int(calb.sum()),
            "ids_with_own_stats": len(st.mu),
            "thresholds": thr,
            "dev": {},
            "syn": {},
            "test": {},
        }
        for g in GROUPS:
            r = ev.metrics(gd[g], thr[g], dnorm, dcls)
            out["dev"][g] = {
                "macro_auc": r["macro_auc"],
                "pooled_auc": r["pooled_auc"],
                "fpr": r["fpr"],
                "tpr": r["tpr"],
            }
        for k in ("synlow", "synhigh"):
            sidx = syn[f"{k}_idx"]
            pos_row = {int(v): i for i, v in enumerate(dev[1])}
            assert all(int(v) in pos_row for v in sidx)  # 人工攻擊都是開發集正常窗改的
            gs = scores(syn[f"{k}_nll"], sidx)
            for g in GROUPS:
                neg = gd[g][dnorm]
                out["syn"].setdefault(k, {})[g] = {
                    "auc": ev.auc(neg, gs[g]),
                    "tpr": float((gs[g] > thr[g]).mean()),
                    "n": len(sidx),
                }
        gt = scores(test[0], test[1])
        tnorm = np.flatnonzero(test[2] == 0)
        tcls = classes_of(test[2], test[3])
        for g in GROUPS:
            r = ev.metrics(gt[g], thr[g], tnorm, tcls, True)
            out["test"][g] = {
                k: r[k] for k in ("pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr")
            } | {"per_class": r["per_class"]}
        per_seed.append(out)

    mean = {}
    for part, keys in (("dev", ("macro_auc", "fpr")),):
        mean[part] = {
            g: {k: float(np.mean([s[part][g][k] for s in per_seed])) for k in keys} for g in GROUPS
        }
    mean["syn"] = {
        k: {
            g: {m: float(np.mean([s["syn"][k][g][m] for s in per_seed])) for m in ("auc", "tpr")}
            for g in GROUPS
        }
        for k in ("synlow", "synhigh")
    }
    # 挑選規則（事前登記）
    base = mean["syn"]["synlow"]["G0"]["tpr"]
    passed = []
    for g in GROUPS[1:]:
        ok = (
            mean["dev"][g]["macro_auc"] >= mean["dev"]["G0"]["macro_auc"] - 0.005
            and mean["syn"]["synhigh"][g]["tpr"] >= mean["syn"]["synhigh"]["G0"]["tpr"] - 0.05
            and mean["dev"][g]["fpr"] <= 0.02
        )
        gain = mean["syn"]["synlow"][g]["tpr"] - base
        if ok and gain >= 0.05:
            passed.append((g, gain))
    chosen = "G0"
    if passed:
        top = max(gain for _, gain in passed)
        chosen = next(g for g, gain in passed if gain >= top - 0.01)  # 差不到 1 個百分點取簡單的
    test_mean = {
        g: {
            k: float(np.mean([s["test"][g][k] for s in per_seed]))
            for k in ("pooled_auc", "macro_auc", "masq5_auc", "inj5_auc", "tpr", "fpr")
        }
        for g in GROUPS
    }
    classes = sorted(per_seed[0]["test"]["G0"]["per_class"])
    per_class = {
        g: {
            c: {
                m: float(np.mean([s["test"][g]["per_class"][c][m] for s in per_seed]))
                for m in ("auc", "tpr")
            }
            for c in classes
        }
        for g in GROUPS
    }
    worse = {
        c: per_class[chosen][c]["auc"] - per_class["G0"][c]["auc"]
        for c in classes
        if per_class[chosen][c]["auc"] < per_class["G0"][c]["auc"] - 0.01
    }
    return {
        "per_seed": per_seed,
        "mean": mean,
        "passed": passed,
        "chosen": chosen,
        "test_mean": test_mean,
        "test_per_class": per_class,
        "classes_worse_than_g0_by_0.01": worse,
        "rule": "低頻人工攻擊偵測率比 G0 高 ≥5 個百分點，且開發 macro 不低 >0.005、"
        "高頻偵測率不低 >5 點、"
        "開發誤報 ≤2%；差 <1 點取簡單的",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", default="g,i,w")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(","))
    segs = road.load_segments(Path(a.raw), cache=Path(a.cache)) if only & {"g", "w"} else None
    for part, fn, args in (
        ("i", part_ablation, (a.runs,)),
        ("w", part_window, (a.runs, segs)),
        ("g", part_aggregation, (a.runs, segs)),
    ):
        if part not in only:
            continue
        res = fn(*args)
        res["preregistration"] = "docs/steps/2.2-19-teacher-supplementary.md"
        name = {"i": "ablation_lstm", "w": "window", "g": "aggregation"}[part]
        (a.out / f"{name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"== {name}")
        if part == "i":
            for arm, r in res["arms"].items():
                m = r["test_mean"]
                line = (
                    f"  {arm:8s} 整體 {m['pooled_auc']:.4f} 偽裝5 {m['masq5_auc']:.4f} "
                    f"TPR {m['tpr']:.3f}"
                )
                if "verdict" in r:
                    c = r["current_minus_arm"]["pooled_auc"]
                    lo, hi = c["ci95"]
                    line += f"｜老師−它 {c['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] {r['verdict']}"
                print(line)
        elif part == "w":
            for w, r in res["windows"].items():
                m = r["mean"]["k5"]
                print(
                    f"  {w:3d} 條 {r['median_ms']:.0f} ms 整體 {m['pooled_auc']:.4f} "
                    f"macro {m['macro_auc']:.4f} "
                    f"TPR {m['tpr']:.3f} FPR {m['fpr']:.3f}"
                )
            print("  ", res["verdict"])
        else:
            for g in GROUPS:
                s = res["mean"]["syn"]
                print(
                    f"  {g} 低頻 TPR {s['synlow'][g]['tpr']:.3f} "
                    f"高頻 TPR {s['synhigh'][g]['tpr']:.3f} "
                    f"開發 macro {res['mean']['dev'][g]['macro_auc']:.4f}｜測試 整體 "
                    f"{res['test_mean'][g]['pooled_auc']:.4f} FPR {res['test_mean'][g]['fpr']:.3f}"
                )
            print("  選定", res["chosen"])


if __name__ == "__main__":
    main()
