# ruff: noqa: E501  (Markdown table rows)
"""2.3-17: apply the registered rules to the locked evaluation and write the report.

Reads ``result.json``, the saved raw scores and ``windows.npz`` from ``student_rerun_eval.py run``,
the lock file, each run's ``metrics.json`` (development history) and the A-part reruns
(recording holdout, synthetic coolant). No model is loaded; the two fusions are recomputed from
the saved raw outputs only for the false-positive sources. Registered in
docs/steps/2.3-17-student-rerun.md.

    PYTHONPATH=src:scripts python scripts/student_rerun_report.py --result <dir>/result \\
        --lock <dir>/lock.json --out <dir>/report
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import student_fm_test as sft

from canfl.student import fm_train

STUDY = sft.STUDY
RUNS = STUDY.parent
RR = RUNS / "student-rerun-20261219"
REPO = Path(__file__).resolve().parents[1]
OLD_HOLDOUT = REPO / "results/student-fm-guided-20261129/holdout-eval"
OLD_COOLANT = REPO / "results/student-synthetic-coolant-20261218/summary.json"
SCALES = ("q_align", "percentile")
SEEDS = (0, 1, 2)
FAMILIES = sft.FAMILIES
VARIANTS = ("score-only", "packfill", "dense", "pack2048", "pack4096", "pack16384")
LABEL = {
    "final": "定案學生",
    "score-only": "只學老師分數",
    "packfill": "知識包上也填空",
    "dense": "逐報文蒸餾",
    "pack2048": "知識包 2,048 窗",
    "pack4096": "知識包 4,096 窗",
    "pack16384": "知識包 16,384 窗",
    "S1": "只填空",
    "S1+score": "填空＋分數",
    "S1+feat": "填空＋特徵",
    "main": "主方法（填空＋分數＋特徵）",
    "C": "標籤參考（＋真實標籤）",
    "LSTM": "LSTM 猜下一條",
}
SIZE = {"S": "小型", "M": "中型"}
COOLANT_SET = {  # 2.3-13 的人工攻擊組
    "synlow": "低頻 ID 改成 0xFF",
    "synhigh": "高頻 ID 改成 0xFF",
    "synins": "低頻 ID 多插一條",
    "coolmasq": "仿冷卻液偽裝",
    "coolins": "仿冷卻液注入",
}
EXTRA = {"P0": "看標籤挑的知識包", "normalpack": "只用正常錄製的知識包", "shuffled": "打亂老師目標"}
METRICS = ("macro10", "macro12", "masq5", "masq4", "pooled", "fpr", "tpr", "dyno_macro10")
CHECK2_LIMIT = sft.TEACHER_GAP + 0.01
CHECK3_LIMIT = -0.01
SIZE_RULE = 0.01  # 2.3-11 change of 11/29 22:20: held-out dev AUROC, main M - main S >= 0.01 -> M


def glabel(g):
    """2.3-12 group code (e.g. ``S1+score-M``, ``main-M-shuffled``) -> Chinese description."""
    parts = g.split("-")
    size = [SIZE[p] for p in parts[1:] if p in SIZE]
    extra = [EXTRA[p] for p in parts[1:] if p in EXTRA]
    return "，".join([LABEL.get(parts[0], parts[0]), *extra, *size])


def stats(values):
    v = np.asarray(values, float)
    if len(v) == 0:
        return {"mean": float("nan"), "sd": None, "n": 0, "values": []}
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
        "n": len(v),
        "values": v.tolist(),
    }


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    half = sft.T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "diffs": d.tolist(),
    }


def verdict(dev, test):
    if dev["ci95"][0] > 0 and test["ci95"][0] > 0:
        return "定案學生較好"
    if dev["ci95"][1] < 0 and test["ci95"][1] < 0:
        return "變體較好"
    return "看不出差別"


def final_seen(s):
    return f"student-fm-guided-20261129/C1b/main-M-s{s}"


def seen(v, s):
    return f"student-rerun-20261219/seen/s-{v}-s{s}"


def loo(fam, v, s):
    return f"student-rerun-20261219/loo/s-{fam}-{v}-s{s}"


def ref(fam, s):
    return f"student-rerun-20261219/loo-ref/s-{fam}-main-s{s}"


def old_loo(fam, g, s):
    return f"student-fm-guided-20261129/C2-loo/{fam}-{g}-s{s}"


def moriano_means(row):
    """Moriano masquerade AUROC: mean over the 5 test-part recordings and over all 13."""
    m = row["moriano"]
    test5 = [v["mean"] for v in m.values() if v["part"] == "test"]
    return {
        "test_part": float(np.mean(test5)),
        "n_test_part": len(test5),
        "all13": float(np.mean([v["mean"] for v in m.values()])),
    }


def group_table(runs, names, scale):
    rows = [runs[n][scale] for n in names]
    out = {p: {k: stats([r[p][k] for r in rows]) for k in METRICS} for p in ("dev", "test")}
    out["q99"] = stats([r["q99"] for r in rows])
    if all("moriano" in r for r in rows):
        mm = [moriano_means(r) for r in rows]
        out["moriano_test_part"] = stats([m["test_part"] for m in mm])
        out["moriano_all13"] = stats([m["all13"] for m in mm])
    return out


def fam_mean(runs, name_of, s, scale, part, key="auc"):
    return float(np.mean([runs[name_of(f, s)][scale][part]["held"][key] for f in FAMILIES]))


# ---------- B part ----------


def part_b(runs):
    out = {"seen": {}, "loo": {}, "gpu_effect": {}, "pack_trend": {}}
    for scale in SCALES:
        seen_rows = {"final": group_table(runs, [final_seen(s) for s in SEEDS], scale)}
        pairs = {}
        for v in VARIANTS:
            names = [seen(v, s) for s in SEEDS]
            seen_rows[v] = group_table(runs, names, scale)
            pairs[v] = {
                f"{p}_{k}": paired(
                    [runs[final_seen(s)][scale][p][k] for s in SEEDS],
                    [runs[seen(v, s)][scale][p][k] for s in SEEDS],
                )
                for p in ("dev", "test")
                for k in ("macro10", "masq5", "tpr", "fpr")
            }
        out["seen"][scale] = {"groups": seen_rows, "paired_final_minus_variant": pairs}

        loo_rows, judge = {}, {}
        for part in ("dev", "test"):
            for key in ("auc", "tpr"):
                loo_rows.setdefault("final_2080ti", {})[f"{part}_{key}"] = stats(
                    [fam_mean(runs, ref, s, scale, part, key) for s in SEEDS]
                )
        for v in VARIANTS:
            row = {}
            for part in ("dev", "test"):
                for key in ("auc", "tpr"):
                    row[f"{part}_{key}"] = stats(
                        [
                            fam_mean(runs, lambda f, s, v=v: loo(f, v, s), s, scale, part, key)
                            for s in SEEDS
                        ]
                    )
            row["per_family_test_auc"] = {
                f: stats([runs[loo(f, v, s)][scale]["test"]["held"]["auc"] for s in SEEDS])
                for f in FAMILIES
            }
            loo_rows[v] = row
            d = {
                part: paired(
                    [fam_mean(runs, ref, s, scale, part) for s in SEEDS],
                    [fam_mean(runs, lambda f, s, v=v: loo(f, v, s), s, scale, part) for s in SEEDS],
                )
                for part in ("dev", "test")
            }
            judge[v] = d | {"verdict": verdict(d["dev"], d["test"])}
        loo_rows["final_2080ti"]["per_family_test_auc"] = {
            f: stats([runs[ref(f, s)][scale]["test"]["held"]["auc"] for s in SEEDS])
            for f in FAMILIES
        }
        out["loo"][scale] = {"groups": loo_rows, "final_minus_variant": judge}

        old = lambda f, s: old_loo(f, "main-M", s)  # noqa: E731
        out["gpu_effect"][scale] = {
            part: {
                "rtx4060ti": stats([fam_mean(runs, old, s, scale, part) for s in SEEDS]),
                "rtx2080ti": stats([fam_mean(runs, ref, s, scale, part) for s in SEEDS]),
                "4060ti_minus_2080ti": paired(
                    [fam_mean(runs, old, s, scale, part) for s in SEEDS],
                    [fam_mean(runs, ref, s, scale, part) for s in SEEDS],
                ),
            }
            for part in ("dev", "test")
        }
        trend = {}
        for size, sv, lv in (
            (2048, "pack2048", "pack2048"),
            (4096, "pack4096", "pack4096"),
            (8192, None, None),
            (16384, "pack16384", "pack16384"),
        ):
            sn = [final_seen(s) if sv is None else seen(sv, s) for s in SEEDS]
            trend[size] = {
                "seen_dev_macro10": stats([runs[n][scale]["dev"]["macro10"] for n in sn]),
                "seen_test_macro10": stats([runs[n][scale]["test"]["macro10"] for n in sn]),
                "held_dev_auc": loo_rows["final_2080ti" if lv is None else lv]["dev_auc"],
                "held_test_auc": loo_rows["final_2080ti" if lv is None else lv]["test_auc"],
            }
        out["pack_trend"][scale] = trend
    return out


# ---------- A part ----------


def stage_groups(lock, stage):
    groups = defaultdict(list)
    for r in lock["runs"]:
        parts = r["run"].split("/")
        if parts[1] == stage:
            groups[parts[2].rsplit("-s", 1)[0]].append(r["run"])
    return {g: sorted(v) for g, v in sorted(groups.items())}


def part_a(runs, lock):
    out = {}
    for scale in SCALES:
        res = {}
        for stage in ("C1b", "C1c", "C3-ctrl"):
            res[stage] = {
                g: group_table(runs, n, scale) for g, n in stage_groups(lock, stage).items()
            }
        loo_stage = stage_groups(lock, "C2-loo")
        loo_groups = defaultdict(dict)
        for name in loo_stage:
            fam = next(f for f in FAMILIES if name.startswith(f + "-"))
            loo_groups[name[len(fam) + 1 :]][fam] = name
        held = {}
        for g, fams in sorted(loo_groups.items()):
            seeds = sorted({int(r.rsplit("-s", 1)[1]) for f in fams for r in loo_stage[fams[f]]})
            have = [s for s in seeds if all(old_loo(f, g, s) in runs for f in FAMILIES)]
            held[g] = {
                "seeds": have,
                **{
                    f"{part}_{key}": stats(
                        [
                            fam_mean(runs, lambda f, s, g=g: old_loo(f, g, s), s, scale, part, key)
                            for s in have
                        ]
                    )
                    for part in ("dev", "test")
                    for key in ("auc", "tpr")
                },
                "per_family_test_auc": {
                    f: stats([runs[old_loo(f, g, s)][scale]["test"]["held"]["auc"] for s in have])
                    for f in FAMILIES
                },
            }
        res["C2-loo"] = held
        # 2.3-11 size rule (11/29 22:20): held-out dev AUROC, main M - main S over 18 pairs
        dm = [
            runs[old_loo(f, "main-M", s)][scale]["dev"]["held"]["auc"]
            for f in FAMILIES
            for s in SEEDS
        ]
        ds = [
            runs[old_loo(f, "main-S", s)][scale]["dev"]["held"]["auc"]
            for f in FAMILIES
            for s in SEEDS
        ]
        diff = float(np.mean(np.asarray(dm) - np.asarray(ds)))
        res["size_rule"] = {
            "main_M_minus_S_held_dev_auc": diff,
            "limit": SIZE_RULE,
            "choice": "M" if diff >= SIZE_RULE else "S",
        }
        # 2.3-14 check 2: development-to-test drop of the final Student's 10-class macro AUROC
        dev = [runs[final_seen(s)][scale]["dev"]["macro10"] for s in SEEDS]
        test = [runs[final_seen(s)][scale]["test"]["macro10"] for s in SEEDS]
        gap = float(np.mean(dev) - np.mean(test))
        res["check2"] = {
            "dev_macro10": stats(dev),
            "test_macro10": stats(test),
            "gap": gap,
            "limit": CHECK2_LIMIT,
            "passed": gap <= CHECK2_LIMIT,
        }
        # 2.3-14 check 3: held-out families on test, main M minus label reference C M, seeds 0-2
        c3 = paired(
            [fam_mean(runs, lambda f, s: old_loo(f, "main-M", s), s, scale, "test") for s in SEEDS],
            [fam_mean(runs, lambda f, s: old_loo(f, "C-M", s), s, scale, "test") for s in SEEDS],
        )
        res["check3"] = {
            "main_minus_C_held_test_auc": c3,
            "limit": CHECK3_LIMIT,
            "passed": c3["mean"] >= CHECK3_LIMIT,
        }
        res["core_pairs"] = {
            f"main-{o}": {
                f"test_{k}": paired(
                    [
                        runs[f"student-fm-guided-20261129/C1b/main-M-s{s}"][scale]["test"][k]
                        for s in SEEDS
                    ],
                    [
                        runs[f"student-fm-guided-20261129/C1b/{o}-M-s{s}"][scale]["test"][k]
                        for s in SEEDS
                    ],
                )
                for k in ("macro10", "masq5", "tpr")
            }
            for o in ("S1", "S1+score", "S1+feat", "C")
        }
        out[scale] = res
    return out


def holdout_compare():
    """Recording holdout (2.3-12 C2-rec): equal-weight false-positive rates, old vs new fusion."""
    out = {}
    for f in sorted((RR / "C2-rec-eval-qalign").glob("holdout-*.json")):
        g = f.stem.removeprefix("holdout-").rsplit("-s", 1)[0]
        new = json.loads(f.read_text(encoding="utf-8"))["equal_weight"]
        old = json.loads((OLD_HOLDOUT / f.name).read_text(encoding="utf-8"))["equal_weight"]
        for k in new:
            out.setdefault(g, {}).setdefault(k, {"q_align": [], "percentile": []})
            out[g][k]["q_align"].append(new[k])
            out[g][k]["percentile"].append(old[k])
    return {
        g: {k: {s: stats(v) for s, v in d.items()} for k, d in m.items()} for g, m in out.items()
    }


def coolant_compare():
    new = json.loads((RR / "syn-coolant-qalign/summary.json").read_text(encoding="utf-8"))
    old = json.loads(OLD_COOLANT.read_text(encoding="utf-8"))
    out = {}
    for label, src in (("q_align", new), ("percentile", old)):
        by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for name, r in src["students"].items():
            g = name.rsplit("-s", 1)[0]
            for st in new["sets"]:
                for k in ("auroc", "detection"):
                    by[g][st][k].append(r[st][k])
        out[label] = {
            g: {st: {k: stats(v) for k, v in d.items()} for st, d in sd.items()}
            for g, sd in by.items()
        }
    out["teacher"] = new["teacher"]
    return out


# ---------- extra metrics ----------


def fp_sources(result_dir, names):
    """Test normal windows by recording: false-positive rate at the global calibration q99, share
    of all false positives, and the rate at the recording's own calibration q99 (>= 100 windows)."""
    w = np.load(result_dir / "windows.npz")
    normal = w["test_label"] == 0
    rec = w["test_recording"]
    cal_rec = np.concatenate([w["cal_a_recording"], w["cal_b_recording"]])
    out = {}
    for n in names:
        z = np.load(result_dir / "scores" / f"{n.replace('/', '__')}.npz")
        comp = sorted({k.split("|")[1] for k in z.files if k.startswith("cal_a|")})
        ca = {c: z[f"cal_a|{c}"] for c in comp}
        cb = {c: z[f"cal_b|{c}"] for c in comp}
        te = {c: z[f"test|{c}"] for c in comp}
        out[n] = {}
        for scale in SCALES:
            q = float(np.quantile(fm_train.fuse(ca, cb, "max", scale), 0.99))
            s = fm_train.fuse(ca, te, "max", scale)
            cal_s = np.concatenate(
                [fm_train.fuse(ca, ca, "max", scale), fm_train.fuse(ca, cb, "max", scale)]
            )
            fp_total = int((s[normal] > q).sum())
            rows = {}
            for r in np.unique(rec[normal]):
                m = normal & (rec == r)
                fp = int((s[m] > q).sum())
                own = cal_rec == r
                row = {
                    "normal_windows": int(m.sum()),
                    "fpr": fp / int(m.sum()),
                    "share_of_fp": fp / fp_total if fp_total else 0.0,
                    "own_calibration_windows": int(own.sum()),
                }
                if own.sum() >= 100:
                    row["fpr_own_q99"] = float((s[m] > np.quantile(cal_s[own], 0.99)).mean())
                rows[str(r)] = row
            out[n][scale] = {"q99": q, "fpr": fp_total / int(normal.sum()), "recordings": rows}
    return out


def early_stop(names):
    """Development history saved during training (old percentile fusion; not recomputed)."""
    out = {}
    for n in names:
        m = json.loads((RUNS / n / "metrics.json").read_text(encoding="utf-8"))
        steps = sorted(m["development"], key=int)
        curve = [m["development"][k]["macro_auc"] for k in steps]
        sel = str(m["selected_step"])
        out[n] = {
            "steps": [int(k) for k in steps],
            "macro_auc": curve,
            "selected_step": int(sel),
            "selected": m["development"][sel]["macro_auc"],
            "best": float(max(curve)),
            "first": curve[0],
            "last": curve[-1],
        }
    return out


# ---------- README ----------


def f4(s, d=4):
    if s["sd"] is None:
        return f"{s['mean']:.{d}f}"
    return f"{s['mean']:.{d}f} ± {s['sd']:.{d}f}"


def ci(p, d=4):
    return f"{p['mean']:+.{d}f}（{p['ci95'][0]:+.{d}f}～{p['ci95'][1]:+.{d}f}）"


def readme(summary):
    b, a = summary["B"], summary["A"]
    L = LABEL
    md = [
        "# 2.3-17 用定案學生重做學生實驗",
        "",
        "自動產生：`scripts/student_rerun_report.py`（資料：`result.json` 和存下的原始分數，"
        "由 `scripts/student_rerun_eval.py` 依鎖定檔只跑一次）。事前登記與判定規則見 "
        "[docs/steps/2.3-17-student-rerun.md](../../docs/steps/2.3-17-student-rerun.md)。"
        "**測試集攻擊窗第 3 次使用。** 平均 ± 標準差是種子 0–2；主合併是新合併 `q_align_max`，"
        "舊合併（百分位）並列。門檻＝合併分數在校準集 B 半的第 99 百分位。",
        "",
        "## B 部分：沒見過的攻擊家族（判定）",
        "",
        "6 家族平均 AUROC。定案學生用 RTX 2080 Ti 上重練的版本（同型卡，D39）。差＝定案－變體，95% 區間。",
        "",
        "| 變體 | 開發：定案 / 變體 | 測試：定案 / 變體 | 差（開發） | 差（測試） | 判定（新合併） | 判定（舊合併） |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS:
        q, p = b["loo"]["q_align"], b["loo"]["percentile"]
        g, fq = q["groups"], q["final_minus_variant"][v]
        md.append(
            f"| {L[v]} | {f4(g['final_2080ti']['dev_auc'])} / {f4(g[v]['dev_auc'])}"
            f" | {f4(g['final_2080ti']['test_auc'])} / {f4(g[v]['test_auc'])}"
            f" | {ci(fq['dev'])} | {ci(fq['test'])} | {fq['verdict']}"
            f" | {p['final_minus_variant'][v]['verdict']} |"
        )
    md += [
        "",
        "### 每個家族（測試 AUROC，新合併）",
        "",
        "| 學生 | " + " | ".join(f"`{f}`" for f in FAMILIES) + " |",
        "|---|" + "---|" * len(FAMILIES),
    ]
    for v in ("final_2080ti", *VARIANTS):
        row = b["loo"]["q_align"]["groups"][v]["per_family_test_auc"]
        name = "定案學生（2080 Ti）" if v == "final_2080ti" else L[v]
        md.append(f"| {name} | " + " | ".join(f4(row[f], 3) for f in FAMILIES) + " |")
    md += [
        "",
        "### 換卡本身的影響（只報）",
        "",
        "| 合併 | 集合 | RTX 4060 Ti（2.3-12） | RTX 2080 Ti（重練） | 差（4060 Ti－2080 Ti） |",
        "|---|---|---|---|---|",
    ]
    for scale in SCALES:
        for part in ("dev", "test"):
            e = b["gpu_effect"][scale][part]
            md.append(
                f"| {scale} | {part} | {f4(e['rtx4060ti'])} | {f4(e['rtx2080ti'])}"
                f" | {ci(e['4060ti_minus_2080ti'])} |"
            )
    md += [
        "",
        "## B 部分：看過的攻擊（只報）",
        "",
        "| 學生 | 開發 10 類 | 測試 10 類 | 測試 12 類 | 測試偽裝 5 類 | 偵測率 | 誤報率 | Moriano（測試 5 段） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scale in SCALES:
        for v in ("final", *VARIANTS):
            g = b["seen"][scale]["groups"][v]
            md.append(
                f"| {L[v]}（{scale}） | {f4(g['dev']['macro10'])} | {f4(g['test']['macro10'])}"
                f" | {f4(g['test']['macro12'])} | {f4(g['test']['masq5'])} | {f4(g['test']['tpr'], 3)}"
                f" | {f4(g['test']['fpr'])} | {f4(g['moriano_test_part'])} |"
            )
    md += [
        "",
        "## 知識包大小的趨勢（新合併）",
        "",
        "| 知識包 | 看過：開發 10 類 | 看過：測試 10 類 | 沒見過：開發 | 沒見過：測試 |",
        "|---|---|---|---|---|",
    ]
    for size, t in b["pack_trend"]["q_align"].items():
        md.append(
            f"| {int(size):,} 窗 | {f4(t['seen_dev_macro10'])} | {f4(t['seen_test_macro10'])}"
            f" | {f4(t['held_dev_auc'])} | {f4(t['held_test_auc'])} |"
        )
    md += [
        "",
        "8,192 窗是定案學生：看過的攻擊用 4060 Ti 的 2.3-12 模型，沒見過的用 2080 Ti 重練版。",
        "",
    ]

    md += [
        "## A 部分：現有模型換新合併",
        "",
        "### 核心組別（2.3-12 C1b）",
        "",
        "| 組別 | 合併 | 開發 10 類 | 測試 10 類 | 測試偽裝 5 類 | 偵測率 | 誤報率 | Moriano（測試 5 段） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in a["q_align"]["C1b"]:
        for scale in SCALES:
            r = a[scale]["C1b"][g]
            mor = f4(r["moriano_test_part"]) if "moriano_test_part" in r else "—"
            md.append(
                f"| {glabel(g)} | {scale} | {f4(r['dev']['macro10'])} | {f4(r['test']['macro10'])}"
                f" | {f4(r['test']['masq5'])} | {f4(r['test']['tpr'], 3)} | {f4(r['test']['fpr'])} | {mor} |"
            )
    for stage, title in (
        ("C1c", "看標籤挑的知識包（C1c）"),
        ("C3-ctrl", "打亂老師目標、只用正常錄製的知識包（C3-ctrl）"),
    ):
        md += [
            "",
            f"### {title}",
            "",
            "| 組別 | 合併 | 開發 10 類 | 測試 10 類 | 偵測率 | 誤報率 |",
            "|---|---|---|---|---|---|",
        ]
        for g in a["q_align"][stage]:
            for scale in SCALES:
                r = a[scale][stage][g]
                md.append(
                    f"| {glabel(g)} | {scale} | {f4(r['dev']['macro10'])} | {f4(r['test']['macro10'])}"
                    f" | {f4(r['test']['tpr'], 3)} | {f4(r['test']['fpr'])} |"
                )
    md += [
        "",
        "### 沒見過的攻擊家族（C2-loo，6 家族平均）",
        "",
        "| 組別 | 合併 | 種子 | 開發 AUROC | 測試 AUROC | 測試偵測率 |",
        "|---|---|---|---|---|---|",
    ]
    for g in a["q_align"]["C2-loo"]:
        for scale in SCALES:
            r = a[scale]["C2-loo"][g]
            md.append(
                f"| {glabel(g)} | {scale} | {','.join(map(str, r['seeds']))} | {f4(r['dev_auc'])}"
                f" | {f4(r['test_auc'])} | {f4(r['test_tpr'], 3)} |"
            )
    md += [
        "",
        "### 登記過的判定，用新合併重判",
        "",
        "| 判定 | 規則 | 新合併 | 舊合併 |",
        "|---|---|---|---|",
    ]
    q, p = a["q_align"], a["percentile"]
    md.append(
        f"| 2.3-11 大小 | 沒見過家族的開發 AUROC，主方法 M－S ≥ 0.01 選 M | "
        f"{q['size_rule']['main_M_minus_S_held_dev_auc']:+.4f} → {q['size_rule']['choice']} | "
        f"{p['size_rule']['main_M_minus_S_held_dev_auc']:+.4f} → {p['size_rule']['choice']} |"
    )
    md.append(
        f"| 2.3-14 檢查 2 | 開發到測試的 10 類平均下降 ≤ {CHECK2_LIMIT:.3f} | "
        f"{q['check2']['gap']:+.4f} → {'通過' if q['check2']['passed'] else '沒過'} | "
        f"{p['check2']['gap']:+.4f} → {'通過' if p['check2']['passed'] else '沒過'} |"
    )
    md.append(
        f"| 2.3-14 檢查 3 | 沒見過家族（測試），主方法－標籤參考 ≥ {CHECK3_LIMIT} | "
        f"{ci(q['check3']['main_minus_C_held_test_auc'])} → {'通過' if q['check3']['passed'] else '沒過'} | "
        f"{ci(p['check3']['main_minus_C_held_test_auc'])} → {'通過' if p['check3']['passed'] else '沒過'} |"
    )
    md += [
        "",
        "### 換錄製（C2-rec，4 段等權平均）",
        "",
        "| 組別 | 合併 | 全域門檻誤報率 | 自己錄製門檻誤報率 | AUROC（樂觀） |",
        "|---|---|---|---|---|",
    ]
    for g, m in summary["holdout"].items():
        for scale in SCALES:
            md.append(
                f"| {glabel(g)} | {scale} | {f4(m['fpr_global_q99'][scale])} | {f4(m['fpr_own_q99'][scale])}"
                f" | {f4(m['auc_vs_development_attacks_optimistic'][scale])} |"
            )
    md += [
        "",
        "### 仿冷卻液人工攻擊（2.3-13）",
        "",
        "| 學生 | 合併 | "
        + " | ".join(COOLANT_SET.get(k, k) for k in summary["coolant"]["q_align"]["main-M"])
        + " |",
        "|---|---|" + "---|" * len(summary["coolant"]["q_align"]["main-M"]),
    ]
    for g in summary["coolant"]["q_align"]:
        for scale in SCALES:
            r = summary["coolant"][scale][g]
            md.append(
                f"| {glabel(g)} | {scale} | "
                + " | ".join(
                    f"{r[st]['auroc']['mean']:.3f} / {r[st]['detection']['mean']:.3f}" for st in r
                )
                + " |"
            )
    md += ["", "格子裡是 AUROC / 偵測率。", ""]

    md += [
        "## 誤報來源（定案學生，測試集正常窗，新合併）",
        "",
        "| 錄製 | 正常窗 | 誤報率 | 占全部誤報 | 自己錄製的校準窗 | 用自己錄製門檻的誤報率 |",
        "|---|---|---|---|---|---|",
    ]
    fps = summary["fp_sources"]
    recs = sorted(fps[final_seen(0)]["q_align"]["recordings"])
    for r in recs:
        rows = [fps[final_seen(s)]["q_align"]["recordings"][r] for s in SEEDS]
        own = [x.get("fpr_own_q99") for x in rows]
        md.append(
            f"| `{r}` | {rows[0]['normal_windows']} | {f4(stats([x['fpr'] for x in rows]))}"
            f" | {f4(stats([x['share_of_fp'] for x in rows]), 3)} | {rows[0]['own_calibration_windows']}"
            f" | {f4(stats(own)) if all(o is not None for o in own) else '—'} |"
        )
    md += [
        "",
        "## 早停曲線（訓練時存的開發集分數，舊合併）",
        "",
        "| 學生 | checkpoint 數 | 選到的步 | 選到的分數 | 最高 | 第一個 | 最後一個 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, e in summary["early_stop"].items():
        md.append(
            f"| `{n}` | {len(e['steps'])} | {e['selected_step']} | {e['selected']:.4f} | {e['best']:.4f}"
            f" | {e['first']:.4f} | {e['last']:.4f} |"
        )
    t = summary["teacher_test"]
    if t is None:
        return "\n".join(md) + "\n"
    md += [
        "",
        "## 老師（參考）",
        "",
        f"老師測試 10 類 {t['macro10']:.4f}、12 類 {t['macro12']:.4f}、"
        f"偽裝 5 類 {t['masq5']:.4f}、偵測率 {t['tpr']:.3f}、"
        f"誤報率 {t['fpr']:.4f}。",
        "",
    ]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--smoke", action="store_true", help="test on a smoke result (dev in test slot)"
    )
    a = ap.parse_args()
    result = json.loads((a.result / "result.json").read_text(encoding="utf-8"))
    lock = json.loads(a.lock.read_text(encoding="utf-8"))
    if result["smoke"] and not a.smoke:
        raise SystemExit("smoke result: pass --smoke to test the report on it")
    if result["lock_sha256"] != sft.sha(a.lock):
        raise SystemExit("result.json was not produced from this lock file")
    runs = result["runs"]
    missing = [r["run"] for r in lock["runs"] if r["run"] not in runs]
    if missing:
        raise SystemExit(f"{len(missing)} locked runs have no result, e.g. {missing[:3]}")
    summary = {
        "preregistration": "docs/steps/2.3-17-student-rerun.md",
        "B": part_b(runs),
        "A": part_a(runs, lock),
        "holdout": holdout_compare(),
        "coolant": coolant_compare(),
        "fp_sources": fp_sources(
            a.result, [final_seen(s) for s in SEEDS] + [seen(v, s) for v in VARIANTS for s in SEEDS]
        ),
        "early_stop": early_stop(
            [final_seen(s) for s in SEEDS] + [seen(v, s) for v in VARIANTS for s in SEEDS]
        ),
        "teacher_test": result.get("teacher_test"),
        "smoke": result["smoke"],
    }
    gpus = defaultdict(int)
    for r in lock["runs"]:
        gpus[f"{r['run'].split('/')[1]}: {r.get('gpu')}"] += 1
    summary["gpus"] = dict(sorted(gpus.items()))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (a.out / "README.md").write_text(readme(summary), encoding="utf-8", newline="\n")
    print("wrote", a.out / "summary.json", a.out / "README.md")


if __name__ == "__main__":
    main()
