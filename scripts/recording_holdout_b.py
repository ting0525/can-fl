"""2.2-18 實驗 B：正常錄製整段輪流留出、訓練量配平。

事前登記：docs/steps/2.2-18-recording-holdout.md。

每個種子 4 個老師：rh-seen（看過全部 12 段）、rh-b1a、rh-b1b、rh-b2（各自整段沒看過幾段錄製），
都練 23,000 窗。第 k 折：
- 門檻＝各老師校準集分數的 q99，不含第 k 折被留出錄製的校準窗（看過、沒看過用同一批錄製）。
- 被留出錄製的測試組窗口（每段最多 1,000 個，每個老師同一批）：誤報率、對 2,090 個攻擊窗的 AUROC。
- B1（判定）＝B1a＋B1b：誤報率差（沒看過 − 看過，窗口合起來）、AUROC 差（看過 − 沒看過，兩折平均）。
- B2、車上校準（本地組窗口 q99 當門檻）、對照檢查（兩者都看過的測試正常窗）只報。
bootstrap 2,000 次（種子 20261204）：被留出的測試窗以 15 秒時間塊重抽，攻擊窗在每類內重抽；
同一次抽樣用在所有老師和種子，差距取 3 種子的平均。

用法：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \\
      scripts/recording_holdout_b.py <ROAD 原始資料> <frames 快取> <runs> <輸出資料夾> [--partial]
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

HOLD = {
    "b1a": [
        "ambient_dyno_drive_basic_short",
        "ambient_dyno_drive_extended_short",
        "ambient_highway_street_driving_diagnostics",
    ],
    "b1b": ["ambient_dyno_drive_basic_long", "ambient_dyno_drive_extended_long"],
    "b2": [
        "ambient_dyno_drive_benign_anomaly",
        "ambient_dyno_reverse",
        "ambient_dyno_drive_winter",
    ],
}
B1 = ("b1a", "b1b")
SEEDS = (0, 1, 2)
B, SEED = 2000, 20261204
LIMIT = {"fpr": 0.01, "auc": 0.01}
BLOCK_S = 15.0


def run_name(fold, s):
    return f"rh-{fold}-s{s}-20261204"


def verdict(point, hi, limit):
    if point > limit:
        return "不通過"
    return "通過" if hi <= limit else "不確定"


class Teacher:
    def __init__(self, runs: Path, name: str):
        d = runs / name
        z = np.load(d / "msgscores-rh.npz")
        self.name = name
        self._thr = {}
        self.cal = screen.window_scores(z["cal_nll"])
        self.cal_rec = z["cal_rec"].astype(str)
        self.test = screen.window_scores(z["test_nll"])
        self.test_idx, self.test_lab = z["test_idx"], z["test_label"]
        self.test_rec = z["test_rec"].astype(str)
        self.part = {}
        for k in z.files:
            if k.endswith("_nll") and "__" in k:
                key = k[: -len("_nll")]
                self.part[key] = (screen.window_scores(z[k]), z[f"{key}_idx"])
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        tr = json.loads((d / "train.json").read_text(encoding="utf-8"))
        self.info = {
            k: cfg.get(k)
            for k in ("seed", "holdout", "max_train", "train_windows", "commit", "host", "gpu")
        }
        self.info |= {k: tr.get(k) for k in ("best_val", "updates", "stopped_by_time")}

    def thr(self, fold):
        if fold not in self._thr:
            keep = ~np.isin(self.cal_rec, HOLD[fold])
            self._thr[fold] = float(np.percentile(self.cal[keep], 99))
        return self._thr[fold]


def blocks_of(idx, segs, wins):
    """窗口 → (片段, 15 秒時間塊) 的編號，給 bootstrap 用。"""
    seg = wins["seg"][idx]
    t = np.array(
        [
            segs[int(s)].frames.ts[int(st)] - segs[int(s)].frames.ts[0]
            for s, st in zip(seg, wins["start"][idx], strict=False)
        ]
    )
    return np.array([f"{s}:{int(x // BLOCK_S)}" for s, x in zip(seg, t, strict=False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--partial", action="store_true", help="有哪些種子算哪些（檢查程式用）")
    a = ap.parse_args()

    seeds = [
        s
        for s in SEEDS
        if all((a.runs / run_name(f, s) / "msgscores-rh.npz").exists() for f in ("seen", *HOLD))
    ]
    if seeds != list(SEEDS) and not a.partial:
        raise SystemExit(f"還沒跑完：只有種子 {seeds}")
    T = {(f, s): Teacher(a.runs, run_name(f, s)) for s in seeds for f in ("seen", *HOLD)}
    ref = T[("seen", seeds[0])]
    for t in T.values():  # 測試集、被留出窗口在每個老師都是同一批
        assert (t.test_idx == ref.test_idx).all(), t.name
        for key, (_, idx) in t.part.items():
            if key in ref.part:
                assert (idx == ref.part[key][1]).all(), (t.name, key)

    segs = road.load_segments(Path(a.raw), cache=Path(a.cache))
    wins = road.make_windows(segs, road.make_blocks(segs, seed=0, scheme="v2"), 128)
    att = np.flatnonzero(ref.test_lab > 0)
    att_cls = np.array([ev.cls_of(r) for r in ref.test_rec[att]])
    by_cls = {c: np.flatnonzero(att_cls == c) for c in sorted(set(att_cls))}
    held = {r: ref.part[f"test__{r}"][1] for f in HOLD for r in HOLD[f]}
    blk = {r: blocks_of(idx, segs, wins) for r, idx in held.items()}
    blk_ix = {r: {b: np.flatnonzero(blk[r] == b) for b in np.unique(blk[r])} for r in held}

    def fold_stats(fold, s, sel=None, att_i=None):
        """一折一個種子：看過／沒看過的誤報數、窗口數、AUROC。sel：每段錄製要用的窗口位置。"""
        S, U = T[("seen", s)], T[(fold, s)]
        att_i = np.arange(len(att)) if att_i is None else att_i
        out = {}
        for who, t in (("seen", S), ("unseen", U)):
            thr = t.thr(fold)
            neg = np.concatenate(
                [t.part[f"test__{r}"][0][sel[r] if sel else slice(None)] for r in HOLD[fold]]
            )
            pos = t.test[att][att_i]
            out[who] = {
                "fp": int((neg > thr).sum()),
                "n": len(neg),
                "auc": ev.auc(neg, pos),
                "thr": thr,
            }
        return out

    def summary(folds, sel=None, att_i=None):
        """多折合起來：誤報率差（窗口合起來）和 AUROC 差（各折平均），3 種子平均。"""
        dfpr, dauc = [], []
        for s in seeds:
            st = {f: fold_stats(f, s, sel, att_i) for f in folds}
            fu = sum(st[f]["unseen"]["fp"] for f in folds) / sum(
                st[f]["unseen"]["n"] for f in folds
            )
            fs = sum(st[f]["seen"]["fp"] for f in folds) / sum(st[f]["seen"]["n"] for f in folds)
            dfpr.append(fu - fs)
            dauc.append(np.mean([st[f]["seen"]["auc"] - st[f]["unseen"]["auc"] for f in folds]))
        return float(np.mean(dfpr)), float(np.mean(dauc))

    point = {"b1": summary(B1), "b2": summary(("b2",))}
    rng = np.random.default_rng(SEED)
    draws = {"b1": [], "b2": []}
    for _ in range(B):
        sel = {}
        for r, bi in blk_ix.items():
            keys = list(bi)
            pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
            sel[r] = np.concatenate([bi[k] for k in pick])
        att_i = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in by_cls.values()])
        for g, folds in (("b1", B1), ("b2", ("b2",))):
            draws[g].append(summary(folds, sel, att_i))
    res = {
        "preregistration": "docs/steps/2.2-18-recording-holdout.md",
        "seeds": seeds,
        "bootstrap": {"draws": B, "seed": SEED, "unit": "15 秒時間塊；攻擊窗每類內"},
    }
    for g in ("b1", "b2"):
        d = np.array(draws[g])
        for j, k in enumerate(("fpr", "auc")):
            ci = [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))]
            res[f"{g}_{k}"] = {"diff": point[g][j], "ci95": ci, "limit": LIMIT[k]}
            if g == "b1":
                res[f"{g}_{k}"]["verdict"] = verdict(point[g][j], ci[1], LIMIT[k])

    # 每段錄製、每個種子的細節；車上校準；對照檢查
    per_rec, per_fold = {}, {}
    for f in HOLD:
        rows = []
        for s in seeds:
            S, U = T[("seen", s)], T[(f, s)]
            st = fold_stats(f, s)
            both = (ref.test_lab == 0) & ~np.isin(ref.test_rec, HOLD[f])
            sanity = {
                who: {
                    "fpr": float((t.test[both] > t.thr(f)).mean()),
                    "auc": ev.auc(t.test[both], t.test[att]),
                }
                for who, t in (("seen", S), ("unseen", U))
            }
            rows.append({"seed": s, "seen": st["seen"], "unseen": st["unseen"], "sanity": sanity})
            for r in HOLD[f]:
                us, ss = U.part[f"test__{r}"][0], S.part[f"test__{r}"][0]
                loc = float(np.percentile(U.part[f"local__{r}"][0], 99))
                per_rec.setdefault(r, {"fold": f, "windows": len(us), "seeds": []})["seeds"].append(
                    {
                        "fpr_seen": float((ss > S.thr(f)).mean()),
                        "fpr_unseen": float((us > U.thr(f)).mean()),
                        "fpr_unseen_local_thr": float((us > loc).mean()),
                        "local_windows": len(U.part[f"local__{r}"][0]),
                        "auc_seen": ev.auc(ss, S.test[att]),
                        "auc_unseen": ev.auc(us, U.test[att]),
                    }
                )
        per_fold[f] = rows
    for _r, d in per_rec.items():
        d["mean"] = {
            k: float(np.mean([x[k] for x in d["seeds"]]))
            for k in ("fpr_seen", "fpr_unseen", "fpr_unseen_local_thr", "auc_seen", "auc_unseen")
        }
    res |= {
        "per_fold": per_fold,
        "per_recording": per_rec,
        "teachers": {t.name: t.info for t in T.values()},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "b.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    for g in ("b1", "b2"):
        for k, unit in (("fpr", 100), ("auc", 1)):
            x = res[f"{g}_{k}"]
            print(
                f"{g} {k} 差 {x['diff'] * unit:+.4f} [{x['ci95'][0] * unit:+.4f}, "
                f"{x['ci95'][1] * unit:+.4f}] {x.get('verdict', '只報')}"
            )
    for _r, d in per_rec.items():
        m = d["mean"]
        print(
            f"  {d['fold']:4s} {r:45s} 誤報 看過 {m['fpr_seen'] * 100:5.2f}% 沒看過 "
            f"{m['fpr_unseen'] * 100:5.2f}% 車上校準 {m['fpr_unseen_local_thr'] * 100:5.2f}%"
            f"｜AUROC {m['auc_seen']:.4f} {m['auc_unseen']:.4f}"
        )


if __name__ == "__main__":
    main()
