"""2.2-22 補充評估（事前登記：docs/steps/2.2-22-eval-supplement.md）。

只讀已經算好的分數，在筆電用 CPU 算；不重訓、不重新打分；全部只報數字（事後分析）。
- 核對 0a～0e：重算定案老師、從零老師的測試合併 AUROC；學生 test-result.json 的 macro10、偵測率；
  重建窗口表對上測試分數檔；整段打分切出的測試窗分數對上測試分數檔。任何一項不合就停。
- A：拿掉 accelerator 的成績（老師 3 種子；學生從 test-result.json 的逐類結果算）。
- B：定案對從零：相同誤報率下的偵測率、校準門檻、低誤報區部分 AUROC、ROC 點、同種子配對區間。
- C：按注入條數分層的偵測率（老師）。
- D1：同一段錄製內，攻擊窗對攻擊開始前的正常窗（老師，整段打分）。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn --with scipy \\
        python scripts/eval_supplement_20261221.py <ROAD> <快取> <runs> <結果> <中間檔> \\
        [--only a,b,c,d1]
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_auc_score, roc_curve

from canfl.teacher import road, screen

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")

FINAL = ev.GROUPS["current"]
SCRATCH = ev.GROUPS["scratch"]
EXPECT = {
    FINAL[0]: 0.9723,
    FINAL[1]: 0.9728,
    FINAL[2]: 0.9712,
    SCRATCH[0]: 0.9562,
    SCRATCH[1]: 0.9632,
    SCRATCH[2]: 0.9605,
}
T975 = 4.303  # t 分布 95%，自由度 2（3 對）
ACC = "accelerator"
COOL = ("max_engine_coolant_temp", "masq_max_engine_coolant_temp")
FPRS = (0.005, 0.01, 0.02, 0.0263, 0.05)
CAL_Q = (0.99, 0.975)
PAUC = (0.01, 0.05)
LAYERS = (("1", 1, 1), ("2-4", 2, 4), ("5-16", 5, 16), (">=17", 17, 10**9))
WIN, TOP = 128, 5
MIN_PRE = 20
B, BOOT_SEED = 2000, 20261221
STUDENT = {"main": "main-M", "C": "C-M", "S1": "S1-M"}
STUDENT_RESULT = REPO / "results" / "student-rerun-20261219" / "test-result.json"
HOLDOUT_A = REPO / "results" / "recording-holdout-20261204" / "a.json"
RR_CAPTURES = REPO / "results" / "teacher-rerun-final-20261219" / "captures.json"
NOTE = "事後分析，只報數字，不下判定，不改定案老師或學生（2.2-22）"


def stats(xs):
    a = np.asarray(xs, float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return {"values": a.tolist(), "mean": float(a.mean()), "sd": sd}


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = float(d.mean())
    h = T975 * float(d.std(ddof=1)) / np.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "ci95": [m - h, m + h]}


def rate(x, thr):
    return float((np.asarray(x) > thr).mean()) if len(x) else None


def top5(nll, st):
    w = nll[st : st + WIN]
    return float(np.sort(np.nan_to_num(w, nan=-np.inf))[-TOP:].mean())


def write(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------- 核對 ----------


def check_models(models, out):
    rows, ok = {}, True
    for n, m in models.items():
        normal, _, by_cls = ev.split_index(m, "test")
        got = ev.metrics(m.sets["test"]["s"], m.thr, normal, by_cls)["pooled_auc"]
        good = round(got, 4) == EXPECT[n]
        ok &= good
        rows[n] = {"pooled_auc": got, "expect": EXPECT[n], "ok": good}
    for key in ("dev", "test"):
        ref = models[FINAL[0]].sets[key]
        for n, m in models.items():
            same = bool((m.sets[key]["idx"] == ref["idx"]).all())
            ok &= same
            rows[n][f"{key}_same_windows"] = same
    out["0a_0b"] = {"ok": ok, "models": rows}
    return ok


def student_row(pc: dict) -> dict:
    classes = sorted(pc)
    seen = [c for c in classes if c not in COOL]

    def summ(cs):
        n = sum(pc[c]["n"] for c in cs)
        return {
            "n_attack": n,
            "macro_auc": float(np.mean([pc[c]["auc"] for c in cs])),
            "tpr": float(sum(pc[c]["n"] * pc[c]["tpr"] for c in cs) / n),
        }

    return {
        "all12": summ(classes),
        "all11_no_acc": summ([c for c in classes if c != ACC]),
        "seen10": summ(seen),
        "seen9_no_acc": summ([c for c in seen if c != ACC]),
        "accelerator": pc.get(ACC),
    }


def check_student(out):
    tr = json.loads(STUDENT_RESULT.read_text(encoding="utf-8"))
    rows, ok = {}, True
    for tag in STUDENT.values():
        for s in range(3):
            key = f"student-fm-guided-20261129/C1b/{tag}-s{s}"
            x = tr["runs"][key]["q_align"]["test"]
            r = student_row(x["per_class"])
            d = {
                "macro10": abs(r["seen10"]["macro_auc"] - x["macro10"]),
                "macro12": abs(r["all12"]["macro_auc"] - x["macro12"]),
                "tpr": abs(r["all12"]["tpr"] - x["tpr"]),
            }
            good = max(d.values()) < 1e-9
            ok &= good
            rows[key] = {"abs_diff": d, "ok": good}
    out["0c"] = {"ok": ok, "runs": rows}
    return ok, tr


def window_table(raw, cache):
    segs = road.load_segments(Path(raw), cache=Path(cache))
    blocks = road.make_blocks(segs, seed=0, scheme="v2")
    return segs, road.make_windows(segs, blocks, WIN)


def check_windows(segs, wins, m, out):
    t = m.sets["test"]
    idx = t["idx"]
    names = np.array([segs[int(s)].name.split("#")[0] for s in wins["seg"][idx]])
    rec = np.array([str(r).split("#")[0] for r in t["rec"]])
    res = {
        "n_test": len(idx),
        "n_ok": len(idx) == 3090,
        "label_ok": bool((wins["label"][idx] == t["lab"]).all()),
        "recording_ok": bool((names == rec).all()),
    }
    res["ok"] = res["n_ok"] and res["label_ok"] and res["recording_ok"]
    out["0d"] = res
    return res["ok"]


class Captures:
    """整段打分（runs/<老師>/capture-nll/），每個片段讀一次；長度、注入標記都要跟錄製一致。"""

    def __init__(self, runs: Path, segs):
        self.runs, self.segs, self.cache = runs, segs, {}

    def nll(self, name: str, si: int):
        k = (name, si)
        if k not in self.cache:
            s = self.segs[si]
            p = self.runs / name / "capture-nll" / f"{s.name.replace('#', '_')}.npz"
            z = np.load(p)
            if len(z["nll"]) != len(s.frames) or not (z["injected"] == s.frames.injected).all():
                raise SystemExit(f"{p}：長度或注入標記跟錄製不合")
            self.cache[k] = z["nll"]
        return self.cache[k]

    def drop(self, name: str):
        self.cache = {k: v for k, v in self.cache.items() if k[0] != name}


def check_captures(models, segs, wins, caps: Captures, out):
    res, ok = {}, True
    for n in FINAL:
        t = models[n].sets["test"]
        diffs = []
        for j in np.flatnonzero(t["lab"] > 0):
            i = t["idx"][j]
            si = int(wins["seg"][i])
            if segs[si].kind == ACC:
                continue
            diffs.append(abs(top5(caps.nll(n, si), int(wins["start"][i])) - t["s"][j]))
        mx = float(max(diffs))
        res[n] = {
            "n_windows": len(diffs),
            "max_abs_diff": mx,
            "mean_abs_diff": float(np.mean(diffs)),
        }
        ok &= mx < 0.01
    res["ok"] = bool(ok)
    out["0e"] = res
    return ok


# ---------- A：不含 accelerator ----------


def teacher_block(s, neg, by_cls, thr, classes):
    pos = s[np.concatenate([by_cls[c] for c in classes])]
    return {
        "n_attack": int(len(pos)),
        "pooled_auc": ev.auc(neg, pos),
        "macro_auc": float(np.mean([ev.auc(neg, s[by_cls[c]]) for c in classes])),
        "tpr": rate(pos, thr),
    }


def part_a(models, tr, out):
    blocks = {"test": {}, "dev": {}}
    for key in ("test", "dev"):
        per = {}
        for n in FINAL:
            m = models[n]
            normal, _, by_cls = ev.split_index(m, key)
            s = m.sets[key]["s"]
            neg = s[normal]
            cls = list(by_cls)
            seen = [c for c in cls if c not in COOL]
            per[n] = {
                "fpr": rate(neg, m.thr),
                "all": teacher_block(s, neg, by_cls, m.thr, cls),
                "all_no_acc": teacher_block(s, neg, by_cls, m.thr, [c for c in cls if c != ACC]),
                "seen10": teacher_block(s, neg, by_cls, m.thr, seen),
                "seen9_no_acc": teacher_block(s, neg, by_cls, m.thr, [c for c in seen if c != ACC]),
                "accelerator": teacher_block(s, neg, by_cls, m.thr, [ACC]) if ACC in cls else None,
                "classes": cls,
            }
        agg = {"fpr": stats([per[n]["fpr"] for n in FINAL])}
        for blk in ("all", "all_no_acc", "seen10", "seen9_no_acc", "accelerator"):
            if per[FINAL[0]][blk] is None:
                continue
            agg[blk] = {
                k: stats([per[n][blk][k] for n in FINAL])
                for k in ("pooled_auc", "macro_auc", "tpr")
            }
            agg[blk]["n_attack"] = per[FINAL[0]][blk]["n_attack"]
        blocks[key] = {"per_seed": per, "mean": agg}

    stu = {}
    for g, tag in STUDENT.items():
        rows = [
            student_row(
                tr["runs"][f"student-fm-guided-20261129/C1b/{tag}-s{s}"]["q_align"]["test"][
                    "per_class"
                ]
            )
            for s in range(3)
        ]
        fpr = [
            tr["runs"][f"student-fm-guided-20261129/C1b/{tag}-s{s}"]["q_align"]["test"]["fpr"]
            for s in range(3)
        ]
        agg = {"fpr": stats(fpr)}
        for blk in ("all12", "all11_no_acc", "seen10", "seen9_no_acc"):
            agg[blk] = {k: stats([r[blk][k] for r in rows]) for k in ("macro_auc", "tpr")}
            agg[blk]["n_attack"] = rows[0][blk]["n_attack"]
        agg["accelerator"] = {k: stats([r["accelerator"][k] for r in rows]) for k in ("auc", "tpr")}
        stu[g] = {"runs": [f"C1b/{tag}-s{s}" for s in range(3)], "per_seed": rows, "mean": agg}
    t0 = student_row(tr["teacher_test"]["per_class"])
    mine = blocks["test"]["per_seed"][FINAL[0]]
    cross = {
        "teacher_test_seed0_in_student_file": t0,
        "abs_diff_seen10_macro": abs(t0["seen10"]["macro_auc"] - mine["seen10"]["macro_auc"]),
        "abs_diff_all12_tpr": abs(t0["all12"]["tpr"] - mine["all"]["tpr"]),
    }
    tm = blocks["test"]["mean"]
    sm = stu["main"]["mean"]
    compare = {
        "seen10_macro_auc": sm["seen10"]["macro_auc"]["mean"] - tm["seen10"]["macro_auc"]["mean"],
        "seen9_macro_auc_no_acc": sm["seen9_no_acc"]["macro_auc"]["mean"]
        - tm["seen9_no_acc"]["macro_auc"]["mean"],
        "all12_tpr": sm["all12"]["tpr"]["mean"] - tm["all"]["tpr"]["mean"],
        "all11_tpr_no_acc": sm["all11_no_acc"]["tpr"]["mean"] - tm["all_no_acc"]["tpr"]["mean"],
        "seen10_tpr": sm["seen10"]["tpr"]["mean"] - tm["seen10"]["tpr"]["mean"],
        "seen9_tpr_no_acc": sm["seen9_no_acc"]["tpr"]["mean"] - tm["seen9_no_acc"]["tpr"]["mean"],
    }
    out.update(
        note=NOTE,
        teacher=blocks,
        student=stu,
        student_minus_teacher_means=compare,
        cross_check=cross,
        student_pooled_auc="學生的逐窗分數只在主機二，合併 AUROC 不含 accelerator 的版本沒算",
    )


# ---------- B：定案對從零 ----------


def partial_raw(fpr, tpr, max_fpr):
    """ROC 曲線下、誤報率 0～max_fpr 的面積 ÷ max_fpr（切點照 sklearn 的內插）。"""
    stop = np.searchsorted(fpr, max_fpr, "right")
    y = np.interp(max_fpr, [fpr[stop - 1], fpr[stop]], [tpr[stop - 1], tpr[stop]])
    return float(sk_auc(np.r_[fpr[:stop], max_fpr], np.r_[tpr[:stop], y]) / max_fpr)


def b_model(m):
    t = m.sets["test"]
    normal, _, by_cls = ev.split_index(m, "test")
    s = t["s"]
    neg, pos = s[normal], s[t["lab"] > 0]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    sc = np.r_[neg, pos]
    fpr, tpr, thr = roc_curve(y, sc)
    cal = screen.window_scores(m.cal_nll)
    r = {"pooled_auc": ev.auc(neg, pos), "fixed_fpr": {}, "cal": {}, "pauc": {}, "per_class": {}}
    for f in FPRS:
        th = float(np.quantile(neg, 1 - f))
        r["fixed_fpr"][str(f)] = {"thr": th, "tpr": rate(pos, th), "fpr_actual": rate(neg, th)}
    for q in CAL_Q:
        th = float(np.quantile(cal, q))
        r["cal"][str(q)] = {"thr": th, "tpr": rate(pos, th), "fpr": rate(neg, th)}
    for f in PAUC:
        r["pauc"][str(f)] = {
            "raw_over_maxfpr": partial_raw(fpr, tpr, f),
            "mcclish": float(roc_auc_score(y, sc, max_fpr=f)),
        }
    th1 = r["fixed_fpr"]["0.01"]["thr"]
    for c, ix in by_cls.items():
        r["per_class"][c] = {
            "n": len(ix),
            "tpr_fpr1pct": rate(s[ix], th1),
            "tpr_cal_q99": rate(s[ix], m.thr),
        }
    roc = {"fpr": fpr.round(6).tolist(), "tpr": tpr.round(6).tolist(), "thr": thr.round(5).tolist()}
    roc["thr"][0] = None  # 第一個門檻是 inf
    return r, roc


def part_b(models, out, roc_out):
    per, rocs = {}, {}
    for n in FINAL + SCRATCH:
        per[n], rocs[n] = b_model(models[n])

    def get(name, path):
        x = per[name]
        for p in path:
            x = x[p]
        return x

    metrics = [("pooled_auc",)]
    metrics += [("fixed_fpr", str(f), "tpr") for f in FPRS]
    metrics += [("fixed_fpr", str(f), "fpr_actual") for f in FPRS]
    metrics += [("cal", str(q), k) for q in CAL_Q for k in ("tpr", "fpr")]
    metrics += [("pauc", str(f), k) for f in PAUC for k in ("raw_over_maxfpr", "mcclish")]
    table = {}
    for path in metrics:
        a = [get(n, path) for n in FINAL]
        b = [get(n, path) for n in SCRATCH]
        table["/".join(path)] = {
            "final": stats(a),
            "scratch": stats(b),
            "final_minus_scratch": paired(a, b),
        }
    classes = list(per[FINAL[0]]["per_class"])
    per_class = {
        c: {
            k: {
                "final": stats([per[n]["per_class"][c][k] for n in FINAL]),
                "scratch": stats([per[n]["per_class"][c][k] for n in SCRATCH]),
            }
            for k in ("tpr_fpr1pct", "tpr_cal_q99")
        }
        | {"n": per[FINAL[0]]["per_class"][c]["n"]}
        for c in classes
    }
    out.update(
        note=NOTE,
        pairs=[[a, b] for a, b in zip(FINAL, SCRATCH, strict=True)],
        fixed_fpr_rule="門檻＝測試正常 1,000 窗分數的 (1 − 誤報率) 分位數（np.quantile 線性內插）",
        pauc_rule="raw_over_maxfpr：面積÷最大誤報率（隨機＝最大誤報率÷2）；mcclish：sklearn 標準化",
        table=table,
        per_class=per_class,
        per_model=per,
    )
    roc_out.update(note=NOTE, roc=rocs)


# ---------- C：按注入條數分層 ----------


def layer_of(k: int) -> str:
    for name, lo, hi in LAYERS:
        if lo <= k <= hi:
            return name
    raise ValueError(k)


def part_c(models, wins, out):
    t0 = models[FINAL[0]].sets["test"]
    idx, lab, rec = t0["idx"], t0["lab"], t0["rec"]
    n_inj = wins["n_inj"][idx].astype(int)
    att = np.flatnonzero(lab > 0)
    cls = {j: ev.cls_of(str(rec[j])) for j in att}
    lay = {j: (ACC if cls[j] == ACC else layer_of(n_inj[j])) for j in att}
    names = [x[0] for x in LAYERS] + [ACC]
    groups = {g: np.array([j for j in att if lay[j] == g], int) for g in names}
    classes = sorted(set(cls.values()))
    rows = {g: {"n": len(ix)} for g, ix in groups.items()}
    detail = {}
    missed = []
    for n in FINAL:
        m = models[n]
        s = m.sets["test"]["s"]
        neg = s[lab == 0]
        for g, ix in groups.items():
            rows[g].setdefault("tpr", []).append(rate(s[ix], m.thr))
            rows[g].setdefault("auc", []).append(ev.auc(neg, s[ix]) if len(ix) else None)
        for c in classes:
            for g in names:
                ix = np.array([j for j in att if cls[j] == c and lay[j] == g], int)
                if len(ix):
                    d = detail.setdefault(c, {}).setdefault(g, {"n": len(ix), "tpr": []})
                    d["tpr"].append(rate(s[ix], m.thr))
        miss = np.array([j for j in att if s[j] <= m.thr], int)
        missed.append({g: float(np.mean([lay[j] == g for j in miss])) for g in names})
    for g in names:
        rows[g]["tpr"] = stats(rows[g]["tpr"]) if rows[g]["n"] else None
        rows[g]["auc"] = stats(rows[g]["auc"]) if rows[g]["n"] else None
        rows[g]["share_of_attack_windows"] = rows[g]["n"] / len(att)
        rows[g]["share_of_missed"] = stats([x[g] for x in missed])
    for c in detail:
        for g in detail[c]:
            detail[c][g]["tpr"] = stats(detail[c][g]["tpr"])
    dist = {
        c: {
            "min": int(min(n_inj[j] for j in att if cls[j] == c)),
            "median": float(np.median([n_inj[j] for j in att if cls[j] == c])),
            "max": int(max(n_inj[j] for j in att if cls[j] == c)),
        }
        for c in classes
    }
    out.update(
        note=NOTE,
        layers={name: [lo, hi] for name, lo, hi in LAYERS},
        rule="n_inj＝窗口裡 road.injected_mask 標成注入的報文數；accelerator 整段都標成注入，另列",
        threshold="各種子自己的校準 q99",
        table=rows,
        by_class=detail,
        n_inj_by_class=dist,
    )


# ---------- D1：同一段錄製內 ----------


def capture_files(segs):
    files = {}
    for i, s in enumerate(segs):
        if s.kind in ("normal", ACC):
            continue
        files.setdefault(s.name.split("#")[0], []).append(i)
    return files


def file_windows(segs, sis, nll_of, t0, interval):
    """一個攻擊檔的窗口：分數、有沒有注入、類別。時間從檔案第一條報文起算（同 injected_mask）。"""
    a, b = interval
    sc, inj, first, last = [], [], [], []
    for si in sis:
        s = segs[si]
        nll = nll_of(si)
        t = s.frames.ts - t0
        for st in range(0, len(s.frames) - WIN + 1, WIN):
            sc.append(top5(nll, st))
            inj.append(bool(s.frames.injected[st : st + WIN].any()))
            first.append(t[st])
            last.append(t[st + WIN - 1])
    sc, inj, first, last = map(np.array, (sc, inj, first, last))
    cat = np.full(len(sc), "", object)
    cat[inj] = "attack"
    cat[~inj & (last < a)] = "pre"
    cat[~inj & (first > b)] = "post"
    cat[~inj & (last >= a) & (first <= b)] = "in_interval_noinj"
    pre18 = ~inj & (last < a - 1.0)  # 2.2-18 A 的乾淨窗
    return sc, cat, pre18


def part_d1(models, segs, caps: Captures, raw, inter: Path, out):
    root = Path(raw) / "road" if (Path(raw) / "road").is_dir() else Path(raw)
    meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    parts = road.attack_file_parts(segs, seed=0)
    files = capture_files(segs)
    names = sorted(files)
    t_first = {f: float(segs[files[f][0]].frames.ts[0]) for f in names}
    moriano = json.loads(RR_CAPTURES.read_text(encoding="utf-8"))["captures"]
    seeds = []
    for n in FINAL:
        m = models[n]
        t = m.sets["test"]
        normal = t["lab"] == 0
        neg, neg_rec = t["s"][normal], t["rec"][normal]
        per = {}
        arrays = {}
        for f in names:
            sc, cat, pre18 = file_windows(
                segs,
                files[f],
                lambda si, n=n: caps.nll(n, si),
                t_first[f],
                meta[f]["injection_interval"],
            )
            att, pre = sc[cat == "attack"], sc[cat == "pre"]
            row = {k: int((cat == k).sum()) for k in ("attack", "pre", "in_interval_noinj", "post")}
            row["pre_2218"] = int(pre18.sum())
            row["auc_orig"] = ev.auc(neg, att)
            row["auc_same"] = ev.auc(pre, att) if len(pre) else None
            row["diff"] = row["auc_orig"] - row["auc_same"] if len(pre) else None
            row["auc_same_2218"] = ev.auc(sc[pre18], att) if pre18.any() else None
            row["tpr"] = rate(att, m.thr)
            for k in ("pre", "in_interval_noinj", "post"):
                row[f"fpr_{k}"] = rate(sc[cat == k], m.thr)
            row["fpr_pre_2218"] = rate(sc[pre18], m.thr)
            per[f] = row
            arrays[f] = (sc, cat, pre18)
        caps.drop(n)
        np.savez_compressed(
            inter / f"d1-windows-{n}.npz",
            **{f"{f}__score": a[0] for f, a in arrays.items()},
            **{f"{f}__cat": a[1].astype(str) for f, a in arrays.items()},
        )
        seeds.append(
            {"name": n, "thr": m.thr, "neg": neg, "neg_rec": neg_rec, "per": per, "arrays": arrays}
        )

    # 跟 2.2-18 A 對照（同一個定義應該一樣）
    a18 = json.loads(HOLDOUT_A.read_text(encoding="utf-8"))["per_file"]
    diff18 = []
    for k, sd in enumerate(seeds):
        for f in names:
            r18 = a18[f]["seeds"][k]
            r = sd["per"][f]
            if r18["auc_vs_own_clean"] is not None and r["auc_same_2218"] is not None:
                diff18.append(abs(r18["auc_vs_own_clean"] - r["auc_same_2218"]))
            diff18.append(abs(r18["auc_vs_test_normal"] - r["auc_orig"]))
            diff18.append(abs(r18["clean_windows"] - r["pre_2218"]))

    keys = ["auc_orig", "auc_same", "diff", "auc_same_2218", "tpr"]
    keys += ["fpr_pre", "fpr_in_interval_noinj", "fpr_post", "fpr_pre_2218"]
    per_file = {}
    for f in names:
        base = f.removesuffix("_masquerade")
        r0 = seeds[0]["per"][f]
        row = {
            "kind": "masquerade" if f.endswith("_masquerade") else "injection",
            "class": ev.cls_of(f),
            "part": parts[base],
            "windows": {
                k: r0[k] for k in ("attack", "pre", "pre_2218", "in_interval_noinj", "post")
            },
            "few_pre": r0["pre"] < MIN_PRE,
        }
        for k in keys:
            v = [sd["per"][f][k] for sd in seeds]
            row[k] = stats(v) if all(x is not None for x in v) else None
        if f.endswith("_masquerade"):
            row["moriano_per_capture"] = stats(
                [moriano[n]["moriano"]["per_capture_mean"][f] for n in FINAL]
            )
        per_file[f] = row

    def avg(sel):
        sel = [f for f in sel if per_file[f]["diff"] is not None]
        if not sel:
            return None
        r = {"n_files": len(sel), "files": sel}
        for k in keys:
            vals = [per_file[f][k]["mean"] for f in sel if per_file[f][k] is not None]
            r[k] = float(np.mean(vals)) if vals else None
        by_seed = [np.mean([sd["per"][f]["diff"] for f in sel]) for sd in seeds]
        r["diff_by_seed"] = stats(by_seed)
        return r

    groups = {}
    for kind in ("injection", "masquerade"):
        sel = [f for f in names if per_file[f]["kind"] == kind]
        g = {
            "all": avg(sel),
            "excluding_few_pre": avg([f for f in sel if not per_file[f]["few_pre"]]),
        }
        for p in ("public", "val", "test"):
            g[p] = avg([f for f in sel if per_file[f]["part"] == p])
        groups[kind] = g
    groups["all29"] = {"all": avg(names)}
    # 偽裝 13 段照攻擊種類平均（先檔平均、再 5 類平均），跟 Moriano 規則的算法一樣，並列
    masq = [f for f in names if per_file[f]["kind"] == "masquerade"]
    cats = sorted({per_file[f]["class"] for f in masq})

    def by_cat(vals):
        return float(
            np.mean([np.mean([vals[f] for f in masq if per_file[f]["class"] == c]) for c in cats])
        )

    groups["masquerade_by_category"] = {
        "categories": cats,
        "auc_same": stats([by_cat({f: sd["per"][f]["auc_same"] for f in masq}) for sd in seeds]),
        "auc_orig": stats([by_cat({f: sd["per"][f]["auc_orig"] for f in masq}) for sd in seeds]),
        "moriano": stats([moriano[n]["moriano"]["mean_over_categories"] for n in FINAL]),
    }

    # bootstrap：注入版＋偽裝版當一個行程整組重抽、測試正常窗按錄製重抽（照 2.2-18 A）
    clusters = sorted({f.removesuffix("_masquerade") for f in names})
    recs = sorted(set(seeds[0]["neg_rec"]))
    by_rec = {r: np.flatnonzero(seeds[0]["neg_rec"] == r) for r in recs}
    same = {(k, f): sd["per"][f]["auc_same"] for k, sd in enumerate(seeds) for f in names}
    attw = {
        (k, f): sd["arrays"][f][0][sd["arrays"][f][1] == "attack"]
        for k, sd in enumerate(seeds)
        for f in names
    }
    rng = np.random.default_rng(BOOT_SEED)
    sel_kind = {
        "injection": [f for f in names if per_file[f]["kind"] == "injection"],
        "masquerade": [f for f in names if per_file[f]["kind"] == "masquerade"],
        "all29": names,
    }
    draws = {k: [] for k in sel_kind}
    for _ in range(B):
        neg_i = np.concatenate([by_rec[recs[j]] for j in rng.integers(0, len(recs), len(recs))])
        cl = [clusters[j] for j in rng.integers(0, len(clusters), len(clusters))]
        for kind, allowed in sel_kind.items():
            sel = [f for c in cl for f in allowed if f.removesuffix("_masquerade") == c]
            sel = [f for f in sel if same[(0, f)] is not None]
            if not sel:
                continue
            v = [
                np.mean([ev.auc(sd["neg"][neg_i], attw[(k, f)]) - same[(k, f)] for f in sel])
                for k, sd in enumerate(seeds)
            ]
            draws[kind].append(float(np.mean(v)))
    for kind, d in draws.items():
        tgt = groups[kind]["all"]
        tgt["diff_ci95_bootstrap"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    out.update(
        note=NOTE,
        definitions={
            "attack": "窗口含 ≥ 1 條注入報文（road.injected_mask）",
            "pre": "窗口最後一條報文的時間 < 注入區間開始（主定義）",
            "pre_2218": "沒有注入報文，且最後一條比注入開始早至少 1 秒（2.2-18 A 的乾淨窗）",
            "in_interval_noinj": "跟注入區間重疊、但沒有注入報文（另列）",
            "post": "第一條報文的時間 > 注入區間結束（另列）",
            "auc_orig": "攻擊窗 vs 測試正常 1,000 窗（原本的做法）",
            "auc_same": "攻擊窗 vs 同一檔的攻擊前窗",
            "diff": "auc_orig − auc_same（新錄製效應的粗估；正的＝原本的做法比較好看）",
        },
        threshold="各種子自己的校準 q99",
        windows="每個片段從頭切不重疊的 128 條窗口（不用 capture.tile 最後那個重疊窗）",
        min_pre=MIN_PRE,
        bootstrap={"draws": B, "seed": BOOT_SEED},
        moriano_final=stats([moriano[n]["moriano"]["mean_over_categories"] for n in FINAL]),
        check_vs_2218_max_abs_diff=float(max(diff18)),
        groups=groups,
        per_file=per_file,
        thresholds={sd["name"]: sd["thr"] for sd in seeds},
    )


# ---------- README ----------


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def ms(d, fmt=f4):
    return "—" if d is None else f"{fmt(d['mean'])} ± {fmt(d['sd'])}"


def ci(p, fmt=f4):
    return f"{fmt(p['mean'])}（{fmt(p['ci95'][0])}～{fmt(p['ci95'][1])}）"


def readme(res: dict) -> str:
    L = [
        "# 2.2-22 補充評估（2026-12-21）",
        "",
        f"{NOTE}。登記：[2.2-22](../../docs/steps/2.2-22-eval-supplement.md)。"
        "程式：`scripts/eval_supplement_20261221.py`。",
        "",
        "## 核對",
        "",
        "| 項目 | 結果 |",
        "|---|---|",
    ]
    c = res["checks"]
    for n, r in c["0a_0b"]["models"].items():
        L.append(
            f"| 0a/0b `{n}` 測試合併 AUROC | {r['pooled_auc']:.4f}（應為 {r['expect']}）"
            f" {'✅' if r['ok'] else '❌'} |"
        )
    L.append(f"| 0c 學生 test-result.json 重算 | {'✅' if c['0c']['ok'] else '❌'} |")
    if "0d" in c:
        d = c["0d"]
        L.append(f"| 0d 窗口表對上測試分數檔（{d['n_test']} 窗） | {'✅' if d['ok'] else '❌'} |")
    if "0e" in c:
        e = c["0e"]
        mx = max(v["max_abs_diff"] for k, v in e.items() if k != "ok")
        L.append(f"| 0e 整段打分 vs 測試分數檔，最大差 | {mx:.2e} {'✅' if e['ok'] else '❌'} |")
    if "a" in res:
        a = res["a"]
        tm, sm = a["teacher"]["test"]["mean"], a["student"]
        L += [
            "",
            "## A：不含 accelerator（測試集）",
            "",
            "| 模型 | 10 類 macro | 9 類 macro（不含 acc） | 偵測率 12 類"
            " | 偵測率 11 類（不含 acc） | `accelerator` AUROC／偵測率 |",
            "|---|---|---|---|---|---|",
        ]
        L.append(
            f"| 定案老師 | {ms(tm['seen10']['macro_auc'])} | {ms(tm['seen9_no_acc']['macro_auc'])}"
            f" | {ms(tm['all']['tpr'], pct)} | {ms(tm['all_no_acc']['tpr'], pct)}"
            f" | {ms(tm['accelerator']['macro_auc'])}／{ms(tm['accelerator']['tpr'], pct)} |"
        )
        for g, lab in (("main", "定案學生"), ("C", "標籤參考 C"), ("S1", "只填空 S1")):
            x = sm[g]["mean"]
            L.append(
                f"| {lab} | {ms(x['seen10']['macro_auc'])} | {ms(x['seen9_no_acc']['macro_auc'])}"
                f" | {ms(x['all12']['tpr'], pct)} | {ms(x['all11_no_acc']['tpr'], pct)}"
                f" | {ms(x['accelerator']['auc'])}／{ms(x['accelerator']['tpr'], pct)} |"
            )
        L += ["", "| 老師 | 含 acc | 不含 acc |", "|---|---|---|"]
        L.append(
            f"| 測試合併 AUROC | {ms(tm['all']['pooled_auc'])} |"
            f" {ms(tm['all_no_acc']['pooled_auc'])} |"
        )
        L.append(
            f"| 測試 12 類 → 11 類 macro | {ms(tm['all']['macro_auc'])} |"
            f" {ms(tm['all_no_acc']['macro_auc'])} |"
        )
        dm = a["teacher"]["dev"]["mean"]
        L.append(
            f"| 開發 10 類 → 9 類 macro | {ms(dm['all']['macro_auc'])} |"
            f" {ms(dm['all_no_acc']['macro_auc'])} |"
        )
        L.append(f"| 測試誤報率（不變） | {ms(tm['fpr'], pct)} | {ms(tm['fpr'], pct)} |")
    if "b" in res:
        t = res["b"]["table"]
        L += [
            "",
            "## B：定案（預訓練）對從零，同樣誤報率下的偵測率（測試集）",
            "",
            "| 條件 | 定案 | 從零 | 定案 − 從零（95% 區間） |",
            "|---|---|---|---|",
        ]
        for f in FPRS:
            k = f"fixed_fpr/{f}/tpr"
            L.append(
                f"| 誤報率固定 {f * 100:g}%（事後） | {ms(t[k]['final'], pct)} |"
                f" {ms(t[k]['scratch'], pct)} | {ci(t[k]['final_minus_scratch'], pct)} |"
            )
        for q in CAL_Q:
            k, kf = f"cal/{q}/tpr", f"cal/{q}/fpr"
            L.append(
                f"| 校準 q{q * 100:g} 偵測率 | {ms(t[k]['final'], pct)}"
                f" | {ms(t[k]['scratch'], pct)} | {ci(t[k]['final_minus_scratch'], pct)} |"
            )
            L.append(
                f"| 校準 q{q * 100:g} 誤報率 | {ms(t[kf]['final'], pct)} |"
                f" {ms(t[kf]['scratch'], pct)} | {ci(t[kf]['final_minus_scratch'], pct)} |"
            )
        for f in PAUC:
            for kk, lab in (("raw_over_maxfpr", "面積÷最大誤報率"), ("mcclish", "McClish")):
                k = f"pauc/{f}/{kk}"
                L.append(
                    f"| 部分 AUROC 誤報 ≤ {f * 100:g}%（{lab}） | {ms(t[k]['final'])} |"
                    f" {ms(t[k]['scratch'])} | {ci(t[k]['final_minus_scratch'])} |"
                )
        k = "pooled_auc"
        L.append(
            f"| 測試合併 AUROC | {ms(t[k]['final'])} | {ms(t[k]['scratch'])} |"
            f" {ci(t[k]['final_minus_scratch'])} |"
        )
    if "c" in res:
        t = res["c"]["table"]
        L += [
            "",
            "## C：按注入條數分層（老師，校準 q99）",
            "",
            "| 注入條數 | 窗數 | 佔攻擊窗 | 偵測率 | AUROC | 佔漏報 |",
            "|---|---|---|---|---|---|",
        ]
        for g, r in t.items():
            L.append(
                f"| {g} | {r['n']} | {pct(r['share_of_attack_windows'])} | {ms(r['tpr'], pct)}"
                f" | {ms(r['auc'])} | {ms(r['share_of_missed'], pct)} |"
            )
        names = [x[0] for x in LAYERS] + [ACC]
        L += [
            "",
            "逐類（窗數／3 種子平均偵測率；空白＝這類沒有這層的窗）：",
            "",
            "| 類別 | 注入條數（最少／中位數／最多） | " + " | ".join(names) + " |",
            "|---" * (len(names) + 2) + "|",
        ]
        for cl, d in res["c"]["by_class"].items():
            dist = res["c"]["n_inj_by_class"][cl]
            cells = [f"{d[g]['n']}／{pct(d[g]['tpr']['mean'])}" if g in d else "" for g in names]
            L.append(
                f"| `{cl}` | {dist['min']}／{dist['median']:g}／{dist['max']} | "
                + " | ".join(cells)
                + " |"
            )
    if "d1" in res:
        g = res["d1"]["groups"]
        L += [
            "",
            "## D1：同一段錄製內（老師）",
            "",
            "| 錄製 | 組別 | 檔數 | 原本 AUROC | 同檔 AUROC | 差（原本 − 同檔）"
            " | 偵測率 | 攻擊前誤報 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for kind, lab in (("injection", "注入 16 段"), ("masquerade", "偽裝 13 段")):
            for p, plab in (
                ("all", "全部"),
                ("excluding_few_pre", f"排除攻擊前 < {MIN_PRE} 窗"),
                ("public", "公開"),
                ("val", "驗證"),
                ("test", "測試"),
            ):
                r = g[kind].get(p)
                if not r:
                    continue
                cib = r.get("diff_ci95_bootstrap")
                d = f4(r["diff"]) + (f"（{f4(cib[0])}～{f4(cib[1])}）" if cib else "")
                L.append(
                    f"| {lab} | {plab} | {r['n_files']} | {f4(r['auc_orig'])} |"
                    f" {f4(r['auc_same'])} | {d} | {pct(r['tpr'])} | {pct(r['fpr_pre'])} |"
                )
        r = g["all29"]["all"]
        cib = r["diff_ci95_bootstrap"]
        L.append(
            f"| 29 段合計 | 全部 | {r['n_files']} | {f4(r['auc_orig'])} | {f4(r['auc_same'])}"
            f" | {f4(r['diff'])}（{f4(cib[0])}～{f4(cib[1])}） | {pct(r['tpr'])}"
            f" | {pct(r['fpr_pre'])} |"
        )
        mc = g["masquerade_by_category"]
        L += [
            "",
            "偽裝 13 段照攻擊種類平均（先檔平均、再 5 類平均，3 種子平均 ± 標準差）：",
            "",
            "| 做法 | AUROC |",
            "|---|---|",
            f"| 同檔：攻擊窗 vs 攻擊前窗（這次） | {ms(mc['auc_same'])} |",
            f"| 原本：攻擊窗 vs 測試正常 1,000 窗（這次） | {ms(mc['auc_orig'])} |",
            f"| Moriano 規則（2.2-21，`captures.json`，沒重算） | {ms(mc['moriano'])} |",
        ]
        L += [
            "",
            "逐檔（3 種子平均）：",
            "",
            "| 檔 | 組別 | 攻擊窗 | 攻擊前窗 | 原本 | 同檔 | 差 | 偵測率 | 攻擊前誤報"
            " | 區間內無注入誤報"
            " | 攻擊後誤報 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f, r in res["d1"]["per_file"].items():
            w = r["windows"]
            flag = " ⚠️" if r["few_pre"] else ""

            def m_(k, fmt=f4, r=r):
                return "—" if r[k] is None else fmt(r[k]["mean"])

            L.append(
                f"| `{f}` | {r['part']} | {w['attack']} | {w['pre']}{flag} | {m_('auc_orig')} |"
                f" {m_('auc_same')} | {m_('diff')} | {m_('tpr', pct)} | {m_('fpr_pre', pct)} |"
                f" {m_('fpr_in_interval_noinj', pct)} | {m_('fpr_post', pct)} |"
            )
        L += [
            "",
            f"跟 2.2-18 A 同定義的對照，最大差 {res['d1']['check_vs_2218_max_abs_diff']:.2e}。",
        ]
    L += [
        "",
        "## 檔案",
        "",
        "| 檔 | 內容 |",
        "|---|---|",
        "| `checks.json` | 核對 0a～0e |",
        "| `a.json` | A：老師逐種子、學生逐種子、差 |",
        "| `b.json` | B：所有指標、配對區間、逐類 |",
        "| `b-roc.json` | B：6 個老師的 ROC 點 |",
        "| `c.json` | C：分層、逐類、注入條數分布 |",
        "| `d1.json` | D1：逐檔、分組、bootstrap |",
        "",
        "D1 的逐窗分數和類別在筆電 `C:\\Users\\asd45\\data\\can-fl\\eval-supplement-20261221\\`"
        "（`d1-windows-<老師>.npz`，不進 git）。",
    ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("inter", type=Path)
    ap.add_argument("--only", default="a,b,c,d1")
    a = ap.parse_args()
    only = set(a.only.split(","))
    a.out.mkdir(parents=True, exist_ok=True)
    a.inter.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"checks": {"note": NOTE}}
    models = {n: ev.Model(a.runs, n) for n in FINAL + SCRATCH}
    ok = check_models(models, res["checks"])
    ok_s, tr = check_student(res["checks"])
    ok &= ok_s
    print(f"0a～0c {'通過' if ok else '不合'}（{time.time() - t0:.0f} 秒）", flush=True)
    segs = wins = caps = None
    if ok and only & {"c", "d1"}:
        segs, wins = window_table(a.raw, a.cache)
        ok &= check_windows(segs, wins, models[FINAL[0]], res["checks"])
        caps = Captures(a.runs, segs)
        if ok:
            ok &= check_captures(models, segs, wins, caps, res["checks"])
        print(f"0d～0e {'通過' if ok else '不合'}（{time.time() - t0:.0f} 秒）", flush=True)
    res["checks"]["ok"] = bool(ok)
    write(a.out / "checks.json", res["checks"])
    if not ok:
        raise SystemExit("核對不合，停止（見 checks.json）")
    if "a" in only:
        res["a"] = {}
        part_a(models, tr, res["a"])
        write(a.out / "a.json", res["a"])
        print(f"A 完成（{time.time() - t0:.0f} 秒）", flush=True)
    if "b" in only:
        res["b"], roc = {}, {}
        part_b(models, res["b"], roc)
        write(a.out / "b.json", res["b"])
        (a.out / "b-roc.json").write_text(json.dumps(roc, ensure_ascii=False) + "\n", "utf-8")
        print(f"B 完成（{time.time() - t0:.0f} 秒）", flush=True)
    if "c" in only:
        res["c"] = {}
        part_c(models, wins, res["c"])
        write(a.out / "c.json", res["c"])
        print(f"C 完成（{time.time() - t0:.0f} 秒）", flush=True)
    if "d1" in only:
        res["d1"] = {}
        part_d1(models, segs, caps, a.raw, a.inter, res["d1"])
        write(a.out / "d1.json", res["d1"])
        print(f"D1 完成（{time.time() - t0:.0f} 秒）", flush=True)
    (a.out / "README.md").write_text(readme(res), encoding="utf-8")
    print(f"全部完成（{time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
