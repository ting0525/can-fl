"""2.2-24：2.2-18 的新行程，車上重定門檻後偵測率剩多少。

事前寫好的算法：docs/steps/2.2-24-recording-holdout-tpr.md。只讀 2.2-18 已經算好的分數，
不重訓、不重新打分。測試攻擊窗 2,090 個（使用者 12/25 同意再用一次）。

4 種情況（每段被留出的錄製、每個種子）：
  1 看過的老師＋原門檻；2 沒看過的老師＋原門檻；3 沒看過的老師＋車上門檻（本地組 q99）；
  4 看過的老師＋調到跟 3 同樣誤報的門檻（參考）。

用法：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \\
      scripts/recording_holdout_tpr_20261225.py <runs> <輸出資料夾>
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T_CRIT = 4.303  # t 分布，自由度 2
CASES = ("1", "2", "3", "4")
CASE_NAME = {
    "1": "看過＋原門檻",
    "2": "沒看過＋原門檻",
    "3": "沒看過＋車上門檻",
    "4": "看過＋同誤報門檻（參考）",
}
GROUPS = {"B1": ("b1a", "b1b"), "B2": ("b2",)}


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _module("recording_holdout_b")


def ci(diffs):
    d = np.asarray(diffs, float)
    m = float(d.mean())
    h = T_CRIT * float(d.std(ddof=1)) / np.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "ci95": [m - h, m + h]}


def matched_thr(neg, k):
    """讓 neg 裡剛好 k 個（不計同分）高於門檻：取第 k+1 高分。"""
    s = np.sort(neg)[::-1]
    return float(s[k]) if k < len(s) else float(s[-1]) - 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    T = {
        (f, s): rb.Teacher(a.runs, rb.run_name(f, s)) for s in rb.SEEDS for f in ("seen", *rb.HOLD)
    }
    ref = T[("seen", 0)]
    for t in T.values():
        assert (t.test_idx == ref.test_idx).all(), t.name
    att = np.flatnonzero(ref.test_lab > 0)
    cls = np.array([rb.ev.cls_of(r) for r in ref.test_rec[att]])
    no_acc = cls != "accelerator"
    assert len(att) == 2090 and int(no_acc.sum()) == 1840, (len(att), int(no_acc.sum()))

    # 先核對：重算 2.2-18 每段錄製的 3 個誤報率
    old = json.loads(
        (HERE.parent / "results/recording-holdout-20261204/b.json").read_text(encoding="utf-8")
    )["per_recording"]
    checks, ok = {}, True
    rows = {}  # (錄製, 種子) → 4 種情況
    for f, recs in rb.HOLD.items():
        for s in rb.SEEDS:
            S, U = T[("seen", s)], T[(f, s)]
            pos_s, pos_u = S.test[att], U.test[att]
            for r in recs:
                ss, us = S.part[f"test__{r}"][0], U.part[f"test__{r}"][0]
                loc = float(np.percentile(U.part[f"local__{r}"][0], 99))
                k3 = int((us > loc).sum())
                thr4 = matched_thr(ss, k3)
                thr = {"1": S.thr(f), "2": U.thr(f), "3": loc, "4": thr4}
                neg = {"1": ss, "2": us, "3": us, "4": ss}
                pos = {"1": pos_s, "2": pos_u, "3": pos_u, "4": pos_s}
                rows[(r, s)] = {
                    c: {
                        "thr": thr[c],
                        "fp": int((neg[c] > thr[c]).sum()),
                        "n": len(neg[c]),
                        "fpr": float((neg[c] > thr[c]).mean()),
                        "tpr": float((pos[c] > thr[c]).mean()),
                        "tpr_no_acc": float((pos[c][no_acc] > thr[c]).mean()),
                    }
                    for c in CASES
                }
                o = old[r]["seeds"][rb.SEEDS.index(s)]
                got = {
                    "fpr_seen": rows[(r, s)]["1"]["fpr"],
                    "fpr_unseen": rows[(r, s)]["2"]["fpr"],
                    "fpr_unseen_local_thr": rows[(r, s)]["3"]["fpr"],
                }
                diff = max(abs(got[k] - o[k]) for k in got)
                checks[f"{r}/s{s}"] = diff
                ok &= diff == 0.0
    if not ok:
        raise SystemExit(f"核對沒過：{checks}")

    per_rec = {}
    for f, recs in rb.HOLD.items():
        for r in recs:
            per_rec[r] = {"fold": f, "seeds": [rows[(r, s)] for s in rb.SEEDS]}
            per_rec[r]["mean"] = {
                c: {
                    k: float(np.mean([rows[(r, s)][c][k] for s in rb.SEEDS]))
                    for k in ("thr", "fpr", "tpr", "tpr_no_acc")
                }
                for c in CASES
            }

    summary = {}
    for g, folds in GROUPS.items():
        recs = [r for f in folds for r in rb.HOLD[f]]
        by_seed = {
            c: {
                k: [float(np.mean([rows[(r, s)][c][k] for r in recs])) for s in rb.SEEDS]
                for k in ("fpr", "tpr", "tpr_no_acc")
            }
            for c in CASES
        }
        summary[g] = {
            "recordings": recs,
            "cases": {
                c: {
                    k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                    for k, v in by_seed[c].items()
                }
                for c in CASES
            },
            "diff": {
                f"{x}_minus_{y}": {
                    k: ci(np.subtract(by_seed[x][k], by_seed[y][k]))
                    for k in ("fpr", "tpr", "tpr_no_acc")
                }
                for x, y in (("3", "1"), ("3", "4"), ("2", "1"))
            },
        }

    res = {
        "preregistration": "docs/steps/2.2-24-recording-holdout-tpr.md",
        "source": "2.2-18 的 msgscores-rh.npz（不重訓、不重新打分）",
        "test_attack_windows": {"all": 2090, "no_accelerator": 1840},
        "cases": CASE_NAME,
        "check_vs_2218": {"ok": ok, "max_abs_diff": max(checks.values())},
        "summary": summary,
        "per_recording": per_rec,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tpr.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    print(f"核對 2.2-18 誤報率：通過（最大差 {max(checks.values())}）")
    for g, d in summary.items():
        print(f"== {g}（{len(d['recordings'])} 段，3 種子平均）")
        for c in CASES:
            m = d["cases"][c]
            print(
                f"  {c} {CASE_NAME[c]:12s} 誤報 {m['fpr']['mean'] * 100:5.2f}%  "
                f"偵測率 {m['tpr']['mean'] * 100:5.1f}% ± {m['tpr']['sd'] * 100:.1f}  "
                f"不含 accelerator {m['tpr_no_acc']['mean'] * 100:5.1f}%"
            )
        for k, v in d["diff"].items():
            t = v["tpr"]
            print(
                f"  {k} 偵測率差 {t['mean'] * 100:+.1f}（{t['ci95'][0] * 100:+.1f}～"
                f"{t['ci95'][1] * 100:+.1f}）"
            )
    for r, d in per_rec.items():
        m = d["mean"]
        print(
            f"  {d['fold']:4s} {r:45s} "
            + "  ".join(f"{c}: {m[c]['fpr'] * 100:5.2f}%/{m[c]['tpr'] * 100:5.1f}%" for c in CASES)
        )


if __name__ == "__main__":
    main()
