"""2.3-11 change 4 (C): recording-level bootstrap intervals for the main development comparisons.

The seed intervals in the reports only show training noise. Here the development data are
resampled instead: normal windows by recording (whole recordings drawn with replacement) and
attacks by class (seen-attack comparisons) or by held-out family (leave-one-family). Each arm
is the mean over its seeds at the selected checkpoint; the statistic is the difference of the
macro AUROC of two arms. Percentile 95 % intervals over the draws.

    python scripts/student_fm_bootstrap.py --study <study> --dev <shared>/dev.npz > out.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from canfl.teacher import road

FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
NAME_TO_LABEL = {v: k for k, v in road.ATTACKS.items()}


def selected_scores(run):
    step = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["selected_step"]
    with np.load(run / f"dev-step-{step}.npz") as z:
        return z["labels"], z["fused"].astype(np.float64)


def auc(neg_sorted, pos):
    """Mann-Whitney AUROC of positives against sorted negatives (ties count half)."""
    lo = np.searchsorted(neg_sorted, pos, side="left")
    hi = np.searchsorted(neg_sorted, pos, side="right")
    return float(np.mean((lo + hi) / 2) / len(neg_sorted))


def family_classes(family):
    return [NAME_TO_LABEL[c] for c in (family, "masq_" + family) if c in NAME_TO_LABEL]


def arm_seen(study, stage, stem):
    runs = sorted((study / stage).glob(f"{stem}-s[0-9]"))
    return [selected_scores(r) for r in runs]


def arm_loo(study, stem, c1b_stem=None):
    """Per family, the seeds of a leave-one-family arm (or the C1b runs for S1)."""
    out = {}
    for family in FAMILIES:
        if c1b_stem:
            runs = sorted((study / "C1b").glob(f"{c1b_stem}-s[0-9]"))
        else:
            runs = sorted((study / "C2-loo").glob(f"{family}-{stem}-s[0-9]"))
        out[family] = [selected_scores(r) for r in runs]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    with np.load(args.dev) as z:
        dev_labels, groups = z["label"], z["recording_group"]
    normal_idx = np.flatnonzero(dev_labels == 0)
    recs = np.unique(groups[normal_idx])
    by_rec = [normal_idx[groups[normal_idx] == r] for r in recs]
    classes = sorted(int(c) for c in np.unique(dev_labels) if c > 0)
    rng = np.random.default_rng(args.seed)
    draws = []
    for _ in range(args.draws):
        normals = np.concatenate([by_rec[i] for i in rng.integers(len(by_rec), size=len(by_rec))])
        draws.append(
            (
                normals,
                rng.choice(classes, size=len(classes)),
                rng.choice(FAMILIES, size=len(FAMILIES)),
            )
        )

    def check(scores):
        for labels, _ in scores:
            if not np.array_equal(labels, dev_labels):
                raise ValueError("Development scores are not in the shared development order.")

    def seen_stat(arm, normals, cls):
        vals = []
        for _, s in arm:
            neg = np.sort(s[normals])
            vals.append(np.mean([auc(neg, s[dev_labels == c]) for c in cls]))
        return float(np.mean(vals))

    def loo_stat(arm, normals, fams):
        vals = []
        for family in fams:
            per_seed = []
            for _, s in arm[family]:
                neg = np.sort(s[normals])
                per_seed.append(
                    np.mean([auc(neg, s[dev_labels == c]) for c in family_classes(family)])
                )
            vals.append(np.mean(per_seed))
        return float(np.mean(vals))

    seen = {
        "main-M minus S1-M": ("C1b", "main-M", "C1b", "S1-M"),
        "main-M minus C-M": ("C1b", "main-M", "C1b", "C-M"),
        "main-M minus S1+score-M": ("C1b", "main-M", "C1b", "S1+score-M"),
        "main-S minus S1-S": ("C1b", "main-S", "C1b", "S1-S"),
        "main-M minus main-M-shuffled": ("C1b", "main-M", "C3-ctrl", "main-M-shuffled"),
        "main-M-normalpack minus S1-M": ("C3-ctrl", "main-M-normalpack", "C1b", "S1-M"),
    }
    loo = {
        "main-M minus S1-M": (("main-M", None), ("S1-M", "S1-M")),
        "main-M minus C-M": (("main-M", None), ("C-M", None)),
        "main-M minus S1+score-M": (("main-M", None), ("S1+score-M", None)),
        "main-M minus main-S": (("main-M", None), ("main-S", None)),
    }
    out = {"draws": args.draws, "seed": args.seed, "normal_recordings": len(recs)}
    out["seen"] = {}
    for name, (sa, a, sb, b) in seen.items():
        arm_a, arm_b = arm_seen(args.study, sa, a), arm_seen(args.study, sb, b)
        if not arm_a or not arm_b:
            continue
        check(arm_a + arm_b)
        point = seen_stat(arm_a, normal_idx, classes) - seen_stat(arm_b, normal_idx, classes)
        diffs = [seen_stat(arm_a, n, c) - seen_stat(arm_b, n, c) for n, c, _ in draws]
        out["seen"][name] = {
            "point": point,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "seeds": [len(arm_a), len(arm_b)],
        }
    out["leave_one_family"] = {}
    for name, ((a, ca), (b, cb)) in loo.items():
        arm_a = arm_loo(args.study, a, ca if ca else None)
        arm_b = arm_loo(args.study, b, cb if cb else None)
        check([x for f in FAMILIES for x in arm_a[f] + arm_b[f]])
        point = loo_stat(arm_a, normal_idx, FAMILIES) - loo_stat(arm_b, normal_idx, FAMILIES)
        diffs = [loo_stat(arm_a, n, f) - loo_stat(arm_b, n, f) for n, _, f in draws]
        out["leave_one_family"][name] = {
            "point": point,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "seeds": [len(arm_a[FAMILIES[0]]), len(arm_b[FAMILIES[0]])],
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
