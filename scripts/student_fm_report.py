"""Summarize 2.3-11 stages and apply the registered decision rules (development data only).

python scripts/student_fm_report.py c1a1 <study>/C1a
python scripts/student_fm_report.py c1a2 <study>/C1a --feat win64
python scripts/student_fm_report.py c1b  <study>/C1b
python scripts/student_fm_report.py c1c  <study>/C1c --c1b <study>/C1b
python scripts/student_fm_report.py loo  <study>/C2-loo [--c1b <study>/C1b]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

TIE = 0.005


def load(root, prefix=""):
    runs = {}
    for path in sorted(root.glob(f"{prefix}*/metrics.json")):
        runs[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def mean_sd(values):
    values = np.asarray(values, float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2:
        return {"mean": float(d.mean()), "ci95": None, "n": len(d)}
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "n": len(d),
    }


def by_seed(runs, stem):
    return [runs[f"{stem}-s{s}"] for s in (0, 1, 2) if f"{stem}-s{s}" in runs]


def row(metrics):
    sel = metrics["selected"]["max"]
    return {
        "fused_macro": sel["macro_auc"],
        "dyno_macro": sel["dyno_macro_auc"],
        "road_vs_dyno": sel["road_vs_dyno_normal_auc"],
        "fpr": sel["fpr"],
        "tpr_macro": float(np.mean(list(sel["tpr_per_class"].values()))),
        "mean_fusion_macro": metrics["selected"]["mean"]["macro_auc"],
        "fill_macro": metrics["selected_components"]["fill"]["macro_auc"],
        "head_macro": metrics["selected_components"].get("head", {}).get("macro_auc"),
        "step": metrics["selected_step"],
        "params": metrics["parameters"],
        "cpu_ms": metrics["cpu_ms_per_window"],
        "seconds": metrics["seconds"],
    }


def table(groups):
    keys = ["fused_macro", "dyno_macro", "tpr_macro", "fpr", "fill_macro", "head_macro"]
    out = {}
    for name, ms in groups.items():
        rows = [row(m) for m in ms]
        out[name] = {
            "n": len(rows),
            **{
                k: mean_sd([r[k] for r in rows if r[k] is not None])
                for k in keys
                if any(r[k] is not None for r in rows)
            },
            "steps": [r["step"] for r in rows],
            "params": rows[0]["params"] if rows else None,
            "cpu_ms": mean_sd([r["cpu_ms"] for r in rows]),
            "per_seed_fused": [r["fused_macro"] for r in rows],
            "per_seed_dyno": [r["dyno_macro"] for r in rows],
        }
    return out


def decide(a_name, a, b_name, b, key, tie_to):
    """Higher mean wins; within TIE the registered tie-breaker wins."""
    gap = a[key][0] - b[key][0]
    if abs(gap) <= TIE:
        return tie_to, gap
    return (a_name if gap > 0 else b_name), gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("c1a1", "c1a2", "c1b", "c1c", "ctrl", "loo"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--feat")
    parser.add_argument("--c1b", type=Path, help="C1b runs (P0 comparison, S1 reference)")
    args = parser.parse_args()
    runs = load(args.root)
    report = {}
    if args.stage == "c1a1":
        groups = {f: by_seed(runs, f"S1+feat-M-{f}") for f in ("msg32", "win64")}
        report["table"] = table(groups)
        winner, gap = decide(
            "msg32",
            report["table"]["msg32"],
            "win64",
            report["table"]["win64"],
            "dyno_macro",
            "win64",
        )
        report["decision"] = {
            "feature": winner,
            "msg32_minus_win64_dyno": gap,
            "rule": "dyno macro AUROC; tie<=0.005 -> win64",
        }
    elif args.stage == "c1a2":
        groups = {s: by_seed(runs, f"main-M-{args.feat}-{s}") for s in ("J", "T")}
        report["table"] = table(groups)
        winner, gap = decide(
            "J", report["table"]["J"], "T", report["table"]["T"], "fused_macro", "J"
        )
        report["decision"] = {
            "schedule": winner,
            "J_minus_T_fused": gap,
            "rule": "fused macro AUROC; tie<=0.005 -> J",
        }
    elif args.stage == "c1b":
        groups = {}
        for size in ("S", "M"):
            for group in ("S1", "S1+score", "S1+feat", "main", "C"):
                groups[f"{group}-{size}"] = by_seed(runs, f"{group}-{size}")
        groups["LSTM-S"] = by_seed(runs, "LSTM-S")
        report["table"] = table(groups)
        t = report["table"]
        report["paired"] = {
            f"main-{z} minus {g}-{z}": paired(
                t[f"main-{z}"]["per_seed_fused"], t[f"{g}-{z}"]["per_seed_fused"]
            )
            for z in ("S", "M")
            for g in ("S1", "S1+score", "S1+feat", "C")
        }
        winner, gap = decide("M", t["main-M"], "S", t["main-S"], "fused_macro", "S")
        report["decision"] = {
            "size": winner,
            "M_minus_S_fused": gap,
            "rule": "main fused macro; tie<=0.005 -> S",
        }
    elif args.stage == "c1c":
        # The label-free pack (C1b main) against the label-stratified P0 pack, per size.
        c1b = load(args.c1b)
        groups = {}
        for z in ("S", "M"):
            p0 = by_seed(runs, f"main-P0-{z}")
            if p0:
                groups[f"main-P0-{z}"] = p0
                groups[f"main-{z}"] = by_seed(c1b, f"main-{z}")
        report["table"] = t = table(groups)
        report["paired"] = {
            f"main-{z} minus main-P0-{z}": paired(
                t[f"main-{z}"]["per_seed_fused"], t[f"main-P0-{z}"]["per_seed_fused"]
            )
            for z in ("S", "M")
            if f"main-P0-{z}" in t
        }
    elif args.stage == "ctrl":
        # Change 4 controls (M): shuffled FM targets and a normal-recordings-only pack.
        c1b = load(args.c1b)
        groups = {
            "main-M": by_seed(c1b, "main-M"),
            "S1-M": by_seed(c1b, "S1-M"),
            "main-M-shuffled": by_seed(runs, "main-M-shuffled"),
            "main-M-normalpack": by_seed(runs, "main-M-normalpack"),
        }
        report["table"] = t = table(groups)
        report["paired"] = {
            f"{a} minus {b}": paired(t[a]["per_seed_fused"], t[b]["per_seed_fused"])
            for a, b in (
                ("main-M", "main-M-shuffled"),
                ("main-M-shuffled", "S1-M"),
                ("main-M-normalpack", "S1-M"),
                ("main-M", "main-M-normalpack"),
            )
        }
    else:
        # Arms are group-size (for example main-S); the M runs came from the size check (2.3-11).
        held = defaultdict(dict)
        for name, m in runs.items():
            family, group_size_seed = name.split("-", 1)
            group, size, seed = group_size_seed.rsplit("-", 2)
            classes = m["held_family_development"]["max"]
            mean_classes = m["held_family_development"]["mean"]
            held[(family, f"{group}-{size}")][seed] = {
                "auc": float(np.mean([v["auc"] for v in classes.values()])),
                "tpr": float(np.mean([v["tpr"] for v in classes.values()])),
                "auc_mean_fusion": float(np.mean([v["auc"] for v in mean_classes.values()])),
                "seen_fused_macro": m["selected"]["max"]["macro_auc"],
            }
        families = sorted({f for f, _ in held})
        held_classes = {}
        for name, m in runs.items():
            family = name.split("-", 1)[0]
            held_classes.setdefault(family, list(m["held_family_development"]["max"]))
        if args.c1b:
            # S1 never sees attack data, so its C1b scores on a family's classes are its
            # leave-one-family result (fill score only; both fusions equal the fill score).
            for name, m in load(args.c1b).items():
                group, size, seed = name.rsplit("-", 2)
                if group != "S1":
                    continue
                sel = m["selected"]["max"]
                for family in families:
                    cls = held_classes[family]
                    auc = float(np.mean([sel["per_class"][c] for c in cls]))
                    held[(family, f"S1-{size}")][seed] = {
                        "auc": auc,
                        "tpr": float(np.mean([sel["tpr_per_class"][c] for c in cls])),
                        "auc_mean_fusion": auc,
                        "seen_fused_macro": sel["macro_auc"],
                    }
        arms = sorted({g for _, g in held})
        keys = ("auc", "tpr", "auc_mean_fusion", "seen_fused_macro")
        rows = {}
        for family in families:
            rows[family] = {
                g: {
                    k: mean_sd([held[(family, g)][s][k] for s in sorted(held[(family, g)])])
                    for k in keys
                }
                for g in arms
                if (family, g) in held
            }
        report["families"] = rows
        report["mean_over_families"] = {
            g: {
                k: float(np.mean([rows[f][g][k][0] for f in families if g in rows[f]]))
                for k in ("auc", "tpr", "auc_mean_fusion")
            }
            for g in arms
        }

        def pairs(a, b, key):
            xs, ys = [], []
            for family in families:
                for s in held.get((family, a), {}):
                    if s in held.get((family, b), {}):
                        xs.append(held[(family, a)][s][key])
                        ys.append(held[(family, b)][s][key])
            return paired(xs, ys)

        comparisons = [
            (f"main-{z}", f"{g}-{z}") for z in ("S", "M") for g in ("C", "S1+score", "S1")
        ]
        comparisons.append(("main-M", "main-S"))
        report["paired"] = {
            f"{a} minus {b} ({k})": pairs(a, b, k)
            for a, b in comparisons
            if a in arms and b in arms
            for k in ("auc", "tpr")
        }
        if "main-M" in arms and "main-S" in arms:
            gap = report["paired"]["main-M minus main-S (auc)"]["mean"]
            report["decision"] = {
                "size": "M" if gap >= 0.01 else "S",
                "M_minus_S_held_auc": gap,
                "rule": "held-family development AUROC, paired mean; >= 0.01 -> M, else S",
            }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
