"""2.2-26：補做 2.2-18 沒留出的 3 段正常錄製，並把 2.2-18、2.2-24 的 8 段一起重算成一張表。

事前登記：docs/steps/2.2-26-recording-holdout-rest.md（結果出來前寫好）。

新的兩折（都是「新類型」，同類的錄製都不在訓練裡，只報、不判定）：
  b3a：exercise_all_bits；b3b：drive_radio_infotainment＋idle_radio_infotainment。
看過的對照沿用 2.2-18 的 rh-seen-s{0,1,2}-20261204；它們這 3 段的測試組分數在 msgscores-rh3.npz。

每段被留出的錄製、每個種子，照 2.2-24 算 4 種情況的誤報率和偵測率：
  1 看過＋原門檻；2 沒看過＋原門檻；3 沒看過＋車上門檻（本地組 q99）；
  4 看過＋調到跟 3 同樣誤報的門檻（參考）。
另算 2.2-18 的 AUROC（看過、沒看過）、對照檢查，和 B3 的 bootstrap（2.2-18 的做法）。
新的兩折另外用 760 個開發集攻擊窗算一次（不用測試集的版本）。

用法：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \\
      scripts/recording_holdout_rest_20261227.py <ROAD 原始資料> <frames 快取> <runs> \\
      <輸出資料夾> [--tpr-ref <2.2-24 的 tpr.json>]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from canfl.teacher import road

HERE = Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _module("recording_holdout_b")
ev = rb.ev

NEW = {
    "b3a": ["ambient_dyno_exercise_all_bits"],
    "b3b": ["ambient_dyno_drive_radio_infotainment", "ambient_dyno_idle_radio_infotainment"],
}
HOLD = dict(rb.HOLD) | NEW
GROUPS = {
    "B1": ("b1a", "b1b"),
    "B2": ("b2",),
    "B3": ("b3a", "b3b"),
    "B2+B3": ("b2", "b3a", "b3b"),
    "all": ("b1a", "b1b", "b2", "b3a", "b3b"),
}
GROUP_NAME = {
    "B1": "同類型新行程（2.2-18，5 段）",
    "B2": "新類型（2.2-18，3 段）",
    "B3": "新類型（這次，3 段）",
    "B2+B3": "新類型合計（6 段）",
    "all": "全部留出過的錄製（11 段）",
}
SEEDS = rb.SEEDS
CASES = ("1", "2", "3", "4")
CASE_NAME = {
    "1": "看過＋原門檻",
    "2": "沒看過＋原門檻",
    "3": "沒看過＋車上門檻",
    "4": "看過＋同誤報門檻（參考）",
}
DIFFS = (("3", "1"), ("3", "4"), ("2", "1"))
T_CRIT = 4.303  # t 分布，自由度 2
REPRO = "ambient_dyno_drive_basic_short"
REPRO_TOL = 1e-3
N_TEST_ATT, N_NO_ACC, N_DEV_ATT = 2090, 1840, 760


def run_name(fold, s):
    if fold in NEW:
        return f"rh-{fold}-s{s}-20261227"
    return rb.run_name(fold, s)


class Teacher(rb.Teacher):
    """2.2-18 的 Teacher，再讀補打的分數（看過的老師：msgscores-rh3；新的老師：開發集）。"""

    def __init__(self, runs: Path, name: str):
        super().__init__(runs, name)
        self.repro = None
        self.dev = None
        z = np.load(runs / name / "msgscores-rh.npz")
        extra = runs / name / "msgscores-rh3.npz"
        if extra.exists():
            z3 = np.load(extra)
            for k in z3.files:
                if k.endswith("_nll") and "__" in k:
                    key = k[: -len("_nll")]
                    pair = (rb.screen.window_scores(z3[k]), z3[f"{key}_idx"])
                    if key == f"test__{REPRO}":
                        self.repro = pair
                    else:
                        assert key not in self.part, (name, key)
                        self.part[key] = pair
            z = z3
        if "dev_nll" in z.files:
            lab = z["dev_label"]
            att = lab > 0
            self.dev = {
                "scores": rb.screen.window_scores(z["dev_nll"])[att],
                "idx": z["dev_idx"][att],
                "rec": z["dev_rec"].astype(str)[att],
            }

    def thr(self, fold):
        if fold not in self._thr:
            keep = ~np.isin(self.cal_rec, HOLD[fold])
            self._thr[fold] = float(np.percentile(self.cal[keep], 99))
        return self._thr[fold]


def matched_thr(neg, k):
    """讓 neg 裡剛好 k 個（不計同分）高於門檻：取第 k+1 高分（同 2.2-24）。"""
    s = np.sort(neg)[::-1]
    return float(s[k]) if k < len(s) else float(s[-1]) - 1e-9


def ci(diffs):
    d = np.asarray(diffs, float)
    m = float(d.mean())
    h = T_CRIT * float(d.std(ddof=1)) / np.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "ci95": [m - h, m + h]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tpr-ref", type=Path, help="2.2-24 的 tpr.json：舊的 8 段要算得一模一樣")
    a = ap.parse_args()

    T = {(f, s): Teacher(a.runs, run_name(f, s)) for s in SEEDS for f in ("seen", *HOLD)}
    ref = T[("seen", 0)]
    checks = {}

    # 核對 1：測試集、被留出窗口、開發攻擊窗在每個老師都是同一批
    for t in T.values():
        assert (t.test_idx == ref.test_idx).all(), t.name
        for key, (_, idx) in t.part.items():
            if key in ref.part:
                assert (idx == ref.part[key][1]).all(), (t.name, key)
    for f in HOLD:
        for r in HOLD[f]:
            assert f"test__{r}" in ref.part, r
    att = np.flatnonzero(ref.test_lab > 0)
    cls = np.array([ev.cls_of(r) for r in ref.test_rec[att]])
    no_acc = cls != "accelerator"
    assert len(att) == N_TEST_ATT and int(no_acc.sum()) == N_NO_ACC, (len(att), no_acc.sum())
    dev_ref = T[("seen", 0)].dev
    assert dev_ref is not None and len(dev_ref["idx"]) == N_DEV_ATT, "看過的老師缺開發集分數"
    for f in NEW:
        for s in SEEDS:
            for t in (T[("seen", s)], T[(f, s)]):
                assert (t.dev["idx"] == dev_ref["idx"]).all(), t.name
    checks["same_windows"] = True

    # 核對 2：現在的程式重打 basic_short，要跟 2.2-18 的分數一樣
    rep = {}
    for s in SEEDS:
        S = T[("seen", s)]
        old_s, old_i = S.part[f"test__{REPRO}"]
        new_s, new_i = S.repro
        assert (old_i == new_i).all(), s
        rep[f"s{s}"] = float(np.max(np.abs(old_s - new_s)))
    checks["repro_max_abs_diff"] = rep
    if max(rep.values()) > REPRO_TOL:
        raise SystemExit(f"重打的分數跟 2.2-18 不一樣：{rep}")

    # 每段錄製、每個種子：4 種情況
    rows = {}
    for f, recs in HOLD.items():
        for s in SEEDS:
            S, U = T[("seen", s)], T[(f, s)]
            pos_s, pos_u = S.test[att], U.test[att]
            for r in recs:
                ss, us = S.part[f"test__{r}"][0], U.part[f"test__{r}"][0]
                loc = float(np.percentile(U.part[f"local__{r}"][0], 99))
                thr = {"1": S.thr(f), "2": U.thr(f), "3": loc}
                thr["4"] = matched_thr(ss, int((us > loc).sum()))
                neg = {"1": ss, "2": us, "3": us, "4": ss}
                pos = {"1": pos_s, "2": pos_u, "3": pos_u, "4": pos_s}
                dev = None
                if f in NEW:
                    dev = {"1": S.dev, "2": U.dev, "3": U.dev, "4": S.dev}
                row = {}
                for c in CASES:
                    row[c] = {
                        "thr": thr[c],
                        "fp": int((neg[c] > thr[c]).sum()),
                        "n": len(neg[c]),
                        "fpr": float((neg[c] > thr[c]).mean()),
                        "tpr": float((pos[c] > thr[c]).mean()),
                        "tpr_no_acc": float((pos[c][no_acc] > thr[c]).mean()),
                    }
                    if dev:
                        row[c]["tpr_dev"] = float((dev[c]["scores"] > thr[c]).mean())
                row["auc_seen"] = ev.auc(ss, pos_s)
                row["auc_unseen"] = ev.auc(us, pos_u)
                row["local_windows"] = len(U.part[f"local__{r}"][0])
                if dev:
                    row["auc_dev_seen"] = ev.auc(ss, S.dev["scores"])
                    row["auc_dev_unseen"] = ev.auc(us, U.dev["scores"])
                rows[(r, s)] = row

    # 核對 3：舊的 8 段，誤報率要跟 2.2-18 的 b.json 一樣；給了 2.2-24 的 tpr.json 也要一樣
    old = json.loads(
        (HERE.parent / "results/recording-holdout-20261204/b.json").read_text(encoding="utf-8")
    )["per_recording"]
    d18 = 0.0
    for f in rb.HOLD:
        for r in HOLD[f]:
            for s in SEEDS:
                o, g = old[r]["seeds"][SEEDS.index(s)], rows[(r, s)]
                got = {
                    "fpr_seen": g["1"]["fpr"],
                    "fpr_unseen": g["2"]["fpr"],
                    "fpr_unseen_local_thr": g["3"]["fpr"],
                    "auc_seen": g["auc_seen"],
                    "auc_unseen": g["auc_unseen"],
                }
                d18 = max(d18, max(abs(got[k] - o[k]) for k in got))
    checks["vs_2218_max_abs_diff"] = d18
    if d18 > 1e-12:
        raise SystemExit(f"舊的 8 段跟 2.2-18 不一樣（最大差 {d18}）")
    if a.tpr_ref:
        t24 = json.loads(a.tpr_ref.read_text(encoding="utf-8"))["per_recording"]
        d24 = 0.0
        for r, d in t24.items():
            for j, s in enumerate(SEEDS):
                for c in CASES:
                    for k in ("thr", "fp", "fpr", "tpr", "tpr_no_acc"):
                        d24 = max(d24, abs(d["seeds"][j][c][k] - rows[(r, s)][c][k]))
        checks["vs_2224_max_abs_diff"] = d24
        if d24 > 1e-12:
            raise SystemExit(f"舊的 8 段跟 2.2-24 不一樣（最大差 {d24}）")

    # 每段錄製的平均
    per_rec = {}
    keys = ("thr", "fpr", "tpr", "tpr_no_acc")
    for f, recs in HOLD.items():
        for r in recs:
            ss = [rows[(r, s)] for s in SEEDS]
            mean = {c: {k: float(np.mean([x[c][k] for x in ss])) for k in keys} for c in CASES}
            for k in ("auc_seen", "auc_unseen", "auc_dev_seen", "auc_dev_unseen"):
                if k in ss[0]:
                    mean[k] = float(np.mean([x[k] for x in ss]))
            if f in NEW:
                for c in CASES:
                    mean[c]["tpr_dev"] = float(np.mean([x[c]["tpr_dev"] for x in ss]))
            per_rec[r] = {"fold": f, "windows": ss[0]["1"]["n"], "seeds": ss, "mean": mean}

    # 各組：先每段等權平均，再 3 種子平均（2.2-24 的做法）
    summary = {}
    for g, folds in GROUPS.items():
        recs = [r for f in folds for r in HOLD[f]]
        ks = ["fpr", "tpr", "tpr_no_acc"] + (["tpr_dev"] if all(f in NEW for f in folds) else [])
        by_seed = {
            c: {k: [float(np.mean([rows[(r, s)][c][k] for r in recs])) for s in SEEDS] for k in ks}
            for c in CASES
        }
        aucs = {
            k: [float(np.mean([rows[(r, s)][k] for r in recs])) for s in SEEDS]
            for k in ("auc_seen", "auc_unseen")
        }
        summary[g] = {
            "name": GROUP_NAME[g],
            "recordings": recs,
            "cases": {
                c: {
                    k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                    for k, v in by_seed[c].items()
                }
                for c in CASES
            },
            "auc": {k: {"values": v, "mean": float(np.mean(v))} for k, v in aucs.items()},
            "diff": {
                f"{x}_minus_{y}": {k: ci(np.subtract(by_seed[x][k], by_seed[y][k])) for k in ks}
                for x, y in DIFFS
            },
        }

    # B3：2.2-18 的誤報率差（窗口合起來）和 AUROC 差（兩折平均），bootstrap 2,000 次
    segs = road.load_segments(Path(a.raw), cache=Path(a.cache))
    wins = road.make_windows(segs, road.make_blocks(segs, seed=0, scheme="v2"), 128)
    b3 = GROUPS["B3"]
    held = {r: ref.part[f"test__{r}"][1] for f in b3 for r in HOLD[f]}
    blk = {r: rb.blocks_of(idx, segs, wins) for r, idx in held.items()}
    blk_ix = {r: {b: np.flatnonzero(blk[r] == b) for b in np.unique(blk[r])} for r in held}
    by_cls = {c: np.flatnonzero(cls == c) for c in sorted(set(cls))}

    def pooled(sel=None, att_i=None):
        att_i = np.arange(len(att)) if att_i is None else att_i
        dfpr, dauc = [], []
        for s in SEEDS:
            fp = {"seen": 0, "unseen": 0}
            n = {"seen": 0, "unseen": 0}
            auc = []
            for f in b3:
                one = {}
                for who, t in (("seen", T[("seen", s)]), ("unseen", T[(f, s)])):
                    neg = np.concatenate(
                        [t.part[f"test__{r}"][0][sel[r] if sel else slice(None)] for r in HOLD[f]]
                    )
                    fp[who] += int((neg > t.thr(f)).sum())
                    n[who] += len(neg)
                    one[who] = ev.auc(neg, t.test[att][att_i])
                auc.append(one["seen"] - one["unseen"])
            dfpr.append(fp["unseen"] / n["unseen"] - fp["seen"] / n["seen"])
            dauc.append(float(np.mean(auc)))
        return float(np.mean(dfpr)), float(np.mean(dauc))

    point = pooled()
    rng = np.random.default_rng(rb.SEED)
    draws = []
    for _ in range(rb.B):
        sel = {}
        for r, bi in blk_ix.items():
            ks_ = list(bi)
            pick = [ks_[j] for j in rng.integers(0, len(ks_), len(ks_))]
            sel[r] = np.concatenate([bi[k] for k in pick])
        att_i = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in by_cls.values()])
        draws.append(pooled(sel, att_i))
    d = np.array(draws)
    boot = {
        k: {
            "diff": point[j],
            "ci95": [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))],
        }
        for j, k in enumerate(("fpr_unseen_minus_seen", "auc_seen_minus_unseen"))
    }

    # 對照檢查：兩者都看過的測試正常窗
    sanity = {}
    for f in NEW:
        both = (ref.test_lab == 0) & ~np.isin(ref.test_rec, HOLD[f])
        sanity[f] = [
            {
                "seed": s,
                **{
                    who: {
                        "fpr": float((t.test[both] > t.thr(f)).mean()),
                        "auc": ev.auc(t.test[both], t.test[att]),
                    }
                    for who, t in (("seen", T[("seen", s)]), ("unseen", T[(f, s)]))
                },
            }
            for s in SEEDS
        ]

    res = {
        "preregistration": "docs/steps/2.2-26-recording-holdout-rest.md",
        "folds": {f: HOLD[f] for f in HOLD},
        "test_attack_windows": {"all": N_TEST_ATT, "no_accelerator": N_NO_ACC},
        "dev_attack_windows": N_DEV_ATT,
        "cases": CASE_NAME,
        "checks": checks,
        "summary": summary,
        "b3_bootstrap": {"draws": rb.B, "seed": rb.SEED, **boot},
        "sanity": sanity,
        "per_recording": {
            r: {k: v for k, v in d_.items() if k != "seeds"} for r, d_ in per_rec.items()
        },
        "per_recording_seeds": {r: d_["seeds"] for r, d_ in per_rec.items()},
        "teachers": {t.name: t.info for t in T.values()},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "holdout.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (a.out / "README.md").write_text(readme(res), encoding="utf-8")
    print(readme(res))


def readme(res):
    pct = lambda x: f"{x * 100:.2f}%"  # noqa: E731
    out = [
        "# 2.2-26 正常錄製整段留出：補做剩下的 3 段（自動產生）",
        "",
        f"事前登記：`{res['preregistration']}`。",
        f"核對：{json.dumps(res['checks'], ensure_ascii=False)}",
        "",
        "## 各組（每段等權平均，再 3 種子平均）",
        "",
        "| 組 | 情況 | 誤報率 | 偵測率 | 不含 accelerator |",
        "|---|---|---|---|---|",
    ]
    for g in res["summary"].values():
        for c in CASES:
            m = g["cases"][c]
            out.append(
                f"| {g['name']} | {c} {CASE_NAME[c]} | {pct(m['fpr']['mean'])} | "
                f"{pct(m['tpr']['mean'])} | {pct(m['tpr_no_acc']['mean'])} |"
            )
    out += ["", "## 配對差（3 種子，t 區間）", ""]
    out += ["| 組 | 差 | 誤報率 | 偵測率 |", "|---|---|---|---|"]
    for g in res["summary"].values():
        for k, v in g["diff"].items():
            f_, t_ = v["fpr"], v["tpr"]
            out.append(
                f"| {g['name']} | {k} | {f_['mean'] * 100:+.2f}"
                f"（{f_['ci95'][0] * 100:+.2f}～{f_['ci95'][1] * 100:+.2f}） | "
                f"{t_['mean'] * 100:+.1f}"
                f"（{t_['ci95'][0] * 100:+.1f}～{t_['ci95'][1] * 100:+.1f}） |"
            )
    b = res["b3_bootstrap"]
    out += [
        "",
        "## B3（2.2-18 的算法，bootstrap 2,000 次）",
        "",
        f"- 誤報率差（沒看過 − 看過）：{b['fpr_unseen_minus_seen']['diff'] * 100:+.2f} 個百分點"
        f"（{b['fpr_unseen_minus_seen']['ci95'][0] * 100:+.2f}～"
        f"{b['fpr_unseen_minus_seen']['ci95'][1] * 100:+.2f}）",
        f"- AUROC 差（看過 − 沒看過）：{b['auc_seen_minus_unseen']['diff']:+.4f}"
        f"（{b['auc_seen_minus_unseen']['ci95'][0]:+.4f}～"
        f"{b['auc_seen_minus_unseen']['ci95'][1]:+.4f}）",
        "",
        "## 每段錄製（3 種子平均；誤報率／偵測率）",
        "",
        "| 折 | 錄製 | 窗數 | 1 | 2 | 3 | 4 | AUROC 看過 | AUROC 沒看過 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r, d in res["per_recording"].items():
        m = d["mean"]
        cells = " | ".join(f"{pct(m[c]['fpr'])}／{pct(m[c]['tpr'])}" for c in CASES)
        out.append(
            f"| {d['fold']} | `{r}` | {d['windows']} | {cells} | {m['auc_seen']:.4f} | "
            f"{m['auc_unseen']:.4f} |"
        )
    out += [
        "",
        "## 新的兩折，改用 760 個開發集攻擊窗（不用測試集的版本）",
        "",
        "| 錄製 | 1 偵測率 | 2 | 3 | 4 | AUROC 看過 | AUROC 沒看過 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r, d in res["per_recording"].items():
        if d["fold"] not in NEW:
            continue
        m = d["mean"]
        cells = " | ".join(pct(m[c]["tpr_dev"]) for c in CASES)
        out.append(f"| `{r}` | {cells} | {m['auc_dev_seen']:.4f} | {m['auc_dev_unseen']:.4f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
