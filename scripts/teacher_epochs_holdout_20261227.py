"""2.2-27：5 輪老師的正常錄製整段留出，跟 3 輪比（主要分析不用測試集）。

事前登記：docs/steps/2.2-27-teacher-ep5-holdout.md（結果出來前寫好）。

被留出錄製的正常窗＝那段錄製在校準集裡的窗口（本來就不進那一折的門檻）；攻擊窗＝760 個開發攻擊窗。
門檻＝校準集 q99，不含該折錄製；車上門檻＝本地組 q99。3 輪、5 輪用同一套窗口重算。

判定只看 B1（b1a＋b1b，同類型新行程 5 段）：
  誤報率差＝沒看過 − 看過（窗口合起來），AUROC 差＝看過 − 沒看過（兩折平均），3 種子平均；
  多出來的過擬合＝5 輪的差 − 3 輪的差，容許 1 個百分點、0.01；
  bootstrap 2,000 次（種子 20261227）：被留出窗口 15 秒時間塊、開發攻擊窗每類內重抽。

用法：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \\
      scripts/teacher_epochs_holdout_20261227.py <ROAD 原始資料> <frames 快取> <runs> <輸出資料夾>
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


rb = _module("recording_holdout_b")
ev = rb.ev

HOLD = dict(rb.HOLD) | {
    "b3a": ["ambient_dyno_exercise_all_bits"],
    "b3b": ["ambient_dyno_drive_radio_infotainment", "ambient_dyno_idle_radio_infotainment"],
}
FOLDS = ("b1a", "b1b", "b2", "b3a", "b3b")
B1 = ("b1a", "b1b")
GROUPS = {"B1": B1, "B2": ("b2",), "B3": ("b3a", "b3b"), "all": FOLDS}
GROUP_NAME = {
    "B1": "同類型新行程（5 段，判定用）",
    "B2": "新類型（benign_anomaly；reverse、winter 沒有校準窗）",
    "B3": "新類型（3 段）",
    "all": "全部有校準窗的錄製（9 段）",
}
SEEDS = (0, 1, 2)
EPOCHS = (3, 5)
STEPS = {3: 4314, 5: 7190}
B, SEED = 2000, 20261227
LIMIT = {"fpr": 0.01, "auc": 0.01}
CASES = ("1", "2", "3", "4")
CASE_NAME = {
    "1": "看過＋原門檻",
    "2": "沒看過＋原門檻",
    "3": "沒看過＋車上門檻",
    "4": "看過＋同誤報門檻（參考）",
}
N_DEV_ATT = 760


def run_and_dev(ep, fold, s):
    """老師的資料夾名稱，和開發集分數在哪個檔。"""
    if ep == 5:
        return f"rh5-{fold}-s{s}-20261227", "msgscores-rh.npz"
    if fold == "seen":
        return f"rh-seen-s{s}-20261204", "msgscores-rh3.npz"
    if fold in ("b3a", "b3b"):
        return f"rh-{fold}-s{s}-20261227", "msgscores-rh.npz"
    return f"rh-{fold}-s{s}-20261204", "msgscores-rh3dev.npz"


class Teacher:
    def __init__(self, runs: Path, ep: int, fold: str, s: int):
        name, dev_file = run_and_dev(ep, fold, s)
        d = runs / name
        z = np.load(d / "msgscores-rh.npz")
        self.name, self.ep, self.fold = name, ep, fold
        self.cal = screen.window_scores(z["cal_nll"])
        self.cal_rec = z["cal_rec"].astype(str)
        self.cal_idx = z["cal_idx"]
        zd = np.load(d / dev_file)
        lab = zd["dev_label"]
        sc = screen.window_scores(zd["dev_nll"])
        rec = zd["dev_rec"].astype(str)
        att = lab > 0
        self.dev, self.dev_idx, self.dev_rec = sc[att], zd["dev_idx"][att], rec[att]
        self.devn, self.devn_idx, self.devn_rec = sc[~att], zd["dev_idx"][~att], rec[~att]
        self.local = {
            k[len("local__") : -len("_nll")]: (screen.window_scores(z[k]), z[k[:-4] + "_idx"])
            for k in z.files
            if k.startswith("local__") and k.endswith("_nll")
        }
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        tr = json.loads((d / "train.json").read_text(encoding="utf-8"))
        self.info = {k: cfg.get(k) for k in ("seed", "epochs", "holdout", "max_train", "gpu")}
        self.info |= {k: tr.get(k) for k in ("updates", "stopped_by_time", "best_val")}
        self._thr = {}

    def thr(self, fold):
        if fold not in self._thr:
            keep = ~np.isin(self.cal_rec, HOLD[fold])
            self._thr[fold] = float(np.percentile(self.cal[keep], 99))
        return self._thr[fold]

    def held(self, rec):
        """被留出錄製的正常窗（校準集裡屬於那段錄製的窗口）的分數。"""
        return self.cal[self.cal_rec == rec]


def verdict(point, hi, limit):
    if point > limit:
        return "不通過"
    return "通過" if hi <= limit else "不確定"


def matched_thr(neg, k):
    s = np.sort(neg)[::-1]
    return float(s[k]) if k < len(s) else float(s[-1]) - 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    T = {
        (ep, f, s): Teacher(a.runs, ep, f, s)
        for ep in EPOCHS
        for s in SEEDS
        for f in ("seen", *FOLDS)
    }
    ref = T[(3, "seen", 0)]
    checks = {}
    # 核對：校準窗、開發攻擊窗、本地組窗在每個老師都是同一批
    for t in T.values():
        assert (t.cal_idx == ref.cal_idx).all(), t.name
        assert (t.dev_idx == ref.dev_idx).all(), t.name
        assert (t.devn_idx == ref.devn_idx).all(), t.name
    assert len(ref.dev) == N_DEV_ATT, len(ref.dev)
    for f in FOLDS:
        for r in HOLD[f]:
            idx = [T[(ep, f, s)].local[r][1] for ep in EPOCHS for s in SEEDS]
            assert all((i == idx[0]).all() for i in idx), (f, r)
    checks["same_windows"] = True
    steps = {}
    for t in T.values():
        assert float(t.info["epochs"]) == float(t.ep), (t.name, t.info["epochs"])
        steps[t.name] = {
            "updates": t.info["updates"],
            "stopped_by_time": t.info["stopped_by_time"],
            "ok": t.info["updates"] == STEPS[t.ep] and not t.info["stopped_by_time"],
        }
    checks["steps"] = steps
    checks["steps_all_ok"] = all(v["ok"] for v in steps.values())

    cls = np.array([ev.cls_of(r) for r in ref.dev_rec])
    by_cls = {c: np.flatnonzero(cls == c) for c in sorted(set(cls))}
    recs_with = [r for f in FOLDS for r in HOLD[f] if (ref.cal_rec == r).sum() > 0]
    n_held = {r: int((ref.cal_rec == r).sum()) for f in FOLDS for r in HOLD[f]}

    segs = road.load_segments(Path(a.raw), cache=Path(a.cache))
    wins = road.make_windows(segs, road.make_blocks(segs, seed=0, scheme="v2"), 128)
    blk_ix = {}
    for r in [r for f in B1 for r in HOLD[f]]:
        blk = rb.blocks_of(ref.cal_idx[ref.cal_rec == r], segs, wins)
        blk_ix[r] = {b: np.flatnonzero(blk == b) for b in np.unique(blk)}

    def b1_gap(ep, sel=None, att_i=None):
        """一個輪數的 B1：誤報率差（沒看過 − 看過）和 AUROC 差（看過 − 沒看過），3 種子平均。"""
        att_i = np.arange(N_DEV_ATT) if att_i is None else att_i
        dfpr, dauc = [], []
        for s in SEEDS:
            fp = {"seen": 0, "unseen": 0}
            n = {"seen": 0, "unseen": 0}
            auc = []
            for f in B1:
                one = {}
                for who, t in (("seen", T[(ep, "seen", s)]), ("unseen", T[(ep, f, s)])):
                    neg = np.concatenate(
                        [t.held(r)[sel[r] if sel else slice(None)] for r in HOLD[f]]
                    )
                    fp[who] += int((neg > t.thr(f)).sum())
                    n[who] += len(neg)
                    one[who] = ev.auc(neg, t.dev[att_i])
                auc.append(one["seen"] - one["unseen"])
            dfpr.append(fp["unseen"] / n["unseen"] - fp["seen"] / n["seen"])
            dauc.append(float(np.mean(auc)))
        return float(np.mean(dfpr)), float(np.mean(dauc))

    point = {ep: b1_gap(ep) for ep in EPOCHS}
    rng = np.random.default_rng(SEED)
    draws = {ep: [] for ep in EPOCHS}
    for _ in range(B):
        sel = {}
        for r, bi in blk_ix.items():
            keys = list(bi)
            pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
            sel[r] = np.concatenate([bi[k] for k in pick])
        att_i = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in by_cls.values()])
        for ep in EPOCHS:
            draws[ep].append(b1_gap(ep, sel, att_i))
    d = {ep: np.array(draws[ep]) for ep in EPOCHS}
    judge = {}
    for j, k in enumerate(("fpr", "auc")):
        for ep in EPOCHS:
            lo, hi = np.percentile(d[ep][:, j], [2.5, 97.5])
            judge[f"ep{ep}_{k}_gap"] = {
                "diff": point[ep][j],
                "ci95": [float(lo), float(hi)],
                "limit": LIMIT[k],
                "verdict_2218_rule": verdict(point[ep][j], hi, LIMIT[k]),
            }
        ex = d[5][:, j] - d[3][:, j]
        lo, hi = np.percentile(ex, [2.5, 97.5])
        pt = point[5][j] - point[3][j]
        judge[f"extra_{k}"] = {
            "diff": pt,
            "ci95": [float(lo), float(hi)],
            "limit": LIMIT[k],
            "verdict": verdict(pt, hi, LIMIT[k]),
        }
    v = [judge["extra_fpr"]["verdict"], judge["extra_auc"]["verdict"]]
    judge["overall"] = (
        "不通過" if "不通過" in v else ("通過" if v == ["通過", "通過"] else "不確定")
    )

    # 2.2-24 的 4 種情況（只報）
    rows = {}
    for ep in EPOCHS:
        for f in FOLDS:
            for s in SEEDS:
                S, U = T[(ep, "seen", s)], T[(ep, f, s)]
                for r in HOLD[f]:
                    if n_held[r] == 0:
                        continue
                    ss, us = S.held(r), U.held(r)
                    loc = float(np.percentile(U.local[r][0], 99))
                    thr = {"1": S.thr(f), "2": U.thr(f), "3": loc}
                    thr["4"] = matched_thr(ss, int((us > loc).sum()))
                    neg = {"1": ss, "2": us, "3": us, "4": ss}
                    pos = {"1": S.dev, "2": U.dev, "3": U.dev, "4": S.dev}
                    rows[(ep, r, s)] = {
                        c: {
                            "thr": thr[c],
                            "fpr": float((neg[c] > thr[c]).mean()),
                            "tpr": float((pos[c] > thr[c]).mean()),
                        }
                        for c in CASES
                    } | {"auc_seen": ev.auc(ss, S.dev), "auc_unseen": ev.auc(us, U.dev)}
    summary = {}
    for g, folds in GROUPS.items():
        recs = [r for f in folds for r in HOLD[f] if n_held[r] > 0]
        out = {"name": GROUP_NAME[g], "recordings": recs}
        for ep in EPOCHS:
            out[f"ep{ep}"] = {
                c: {
                    k: float(np.mean([[rows[(ep, r, s)][c][k] for r in recs] for s in SEEDS]))
                    for k in ("fpr", "tpr")
                }
                for c in CASES
            } | {
                k: float(np.mean([[rows[(ep, r, s)][k] for r in recs] for s in SEEDS]))
                for k in ("auc_seen", "auc_unseen")
            }
        summary[g] = out
    per_rec = {
        r: {
            "fold": next(f for f in FOLDS if r in HOLD[f]),
            "held_windows": n_held[r],
            **{
                f"ep{ep}": {
                    c: {
                        k: float(np.mean([rows[(ep, r, s)][c][k] for s in SEEDS]))
                        for k in ("fpr", "tpr")
                    }
                    for c in CASES
                }
                | {
                    k: float(np.mean([rows[(ep, r, s)][k] for s in SEEDS]))
                    for k in ("auc_seen", "auc_unseen")
                }
                for ep in EPOCHS
            },
        }
        for r in recs_with
    }

    # 對照檢查：開發集正常窗（扣掉該折錄製），看過、沒看過的誤報率和 AUROC
    sanity = {}
    for ep in EPOCHS:
        for f in FOLDS:
            keep = ~np.isin(ref.devn_rec, HOLD[f])
            sanity[f"ep{ep}_{f}"] = {
                who: {
                    "fpr": float(
                        np.mean(
                            [
                                (T[(ep, w, s)].devn[keep] > T[(ep, w, s)].thr(f)).mean()
                                for s in SEEDS
                            ]
                        )
                    ),
                    "auc": float(
                        np.mean(
                            [ev.auc(T[(ep, w, s)].devn[keep], T[(ep, w, s)].dev) for s in SEEDS]
                        )
                    ),
                }
                for who, w in (("seen", "seen"), ("unseen", f))
            }

    res = {
        "preregistration": "docs/steps/2.2-27-teacher-ep5-holdout.md",
        "held_windows": n_held,
        "dev_attack_windows": N_DEV_ATT,
        "bootstrap": {"draws": B, "seed": SEED},
        "checks": checks,
        "judge_b1": judge,
        "summary": summary,
        "per_recording": per_rec,
        "sanity": sanity,
        "teachers": {t.name: t.info for t in T.values()},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ep5-holdout.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    text = readme(res)
    (a.out / "README.md").write_text(text, encoding="utf-8")
    print(text)


def readme(res):
    def pct(x):
        return f"{x * 100:.2f}%"

    j = res["judge_b1"]
    out = [
        "# 2.2-27 5 輪老師的正常錄製整段留出（自動產生）",
        "",
        f"事前登記：`{res['preregistration']}`。**沒有用測試集**：被留出錄製的正常窗是校準窗，"
        f"攻擊窗是 {res['dev_attack_windows']} 個開發攻擊窗。",
        f"核對：窗口一致 {res['checks']['same_windows']}；"
        f"步數都對 {res['checks']['steps_all_ok']}。",
        "",
        "## 判定：B1（同類型新行程 5 段）",
        "",
        "| 項目 | 3 輪 | 5 輪 | 5 輪多出來的（區間） | 容許 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for k, unit, fmt in (("fpr", 100, "+.2f"), ("auc", 1, "+.4f")):
        e3, e5, ex = j[f"ep3_{k}_gap"], j[f"ep5_{k}_gap"], j[f"extra_{k}"]
        name = "誤報率差（沒看過 − 看過，百分點）" if k == "fpr" else "AUROC 差（看過 − 沒看過）"
        out.append(
            f"| {name} | {e3['diff'] * unit:{fmt}}（{e3['verdict_2218_rule']}） | "
            f"{e5['diff'] * unit:{fmt}}（{e5['verdict_2218_rule']}） | "
            f"{ex['diff'] * unit:{fmt}}"
            f"（{ex['ci95'][0] * unit:{fmt}}～{ex['ci95'][1] * unit:{fmt}}） | "
            f"{ex['limit'] * unit:g} | {ex['verdict']} |"
        )
    out += [
        "",
        f"**整體：{j['overall']}**（3 輪、5 輪括號裡是照 2.2-18 規則各自的判定）",
        "",
        "## 4 種情況（每段等權平均，再 3 種子平均；誤報率／偵測率，偵測率用開發攻擊窗）",
        "",
        "| 組 | 輪數 | 1 看過＋原門檻 | 2 沒看過＋原門檻 | 3 沒看過＋車上門檻 | 4 看過＋同誤報 | "
        "AUROC 看過 | AUROC 沒看過 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in res["summary"].values():
        for ep in EPOCHS:
            m = g[f"ep{ep}"]
            cells = " | ".join(f"{pct(m[c]['fpr'])}／{pct(m[c]['tpr'])}" for c in CASES)
            out.append(
                f"| {g['name']} | {ep} | {cells} | {m['auc_seen']:.4f} | {m['auc_unseen']:.4f} |"
            )
    out += [
        "",
        "## 每段錄製（3 種子平均）",
        "",
        "| 錄製 | 窗數 | 輪數 | 1 | 2 | 3 | 4 | AUROC 看過 | AUROC 沒看過 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r, d in res["per_recording"].items():
        for ep in EPOCHS:
            m = d[f"ep{ep}"]
            cells = " | ".join(f"{pct(m[c]['fpr'])}／{pct(m[c]['tpr'])}" for c in CASES)
            out.append(
                f"| `{r}` | {d['held_windows']} | {ep} | {cells} | {m['auc_seen']:.4f} | "
                f"{m['auc_unseen']:.4f} |"
            )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
