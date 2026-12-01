"""2.3-11 check: label-free checkpoint choice (the last checkpoint instead of the dev-selected one).

Every run already saved its development scores at every checkpoint, so nothing is rescored.
For each run the macro AUROC on seen classes (or on the held-out family) is read at the
selected and at the last checkpoint; the main comparisons are then repeated with the last
checkpoint only, so no attack label is used to choose a model.

    python scripts/student_fm_lastckpt.py --study <study> > report-lastckpt.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from canfl.teacher import road, screen

NAME_TO_LABEL = {v: k for k, v in road.ATTACKS.items()}
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)


def family_classes(family):
    return [NAME_TO_LABEL[c] for c in (family, "masq_" + family) if c in NAME_TO_LABEL]


def macro(path, classes=None):
    with np.load(path) as z:
        labels, fused = z["labels"], z["fused"].astype(np.float64)
    normal = fused[labels == 0]
    cls = classes or sorted(int(c) for c in np.unique(labels) if c > 0)
    return float(np.mean([screen._auc(normal, fused[labels == c]) for c in cls]))


def both(run, classes=None):
    step = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["selected_step"]
    last = max(int(p.stem.split("-")[-1]) for p in run.glob("dev-step-*.npz"))
    return {
        "selected_step": step,
        "last_step": last,
        "selected": macro(run / f"dev-step-{step}.npz", classes),
        "last": macro(run / f"dev-step-{last}.npz", classes),
    }


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "n": len(d),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = {"seen": {}, "leave_one_family": {}, "paired_last": {}}
    # Seen classes: main comparison runs and the two controls.
    arms = defaultdict(dict)
    for stage in ("C1b", "C3-ctrl"):
        for run in sorted((args.study / stage).glob("*-s[0-9]")):
            if not (run / "metrics.json").exists():
                continue
            arm, seed = run.name.rsplit("-", 1)
            arms[arm][seed] = both(run)
    out["seen"] = {
        arm: {
            "selected_mean": float(np.mean([v["selected"] for v in seeds.values()])),
            "last_mean": float(np.mean([v["last"] for v in seeds.values()])),
            "max_drop": float(max(v["selected"] - v["last"] for v in seeds.values())),
            "seeds": seeds,
        }
        for arm, seeds in sorted(arms.items())
    }
    # Held-out family: the family's own classes, read at both checkpoints.
    loo = defaultdict(lambda: defaultdict(dict))
    for run in sorted((args.study / "C2-loo").glob("*-s[0-9]")):
        family, rest = run.name.split("-", 1)
        arm, seed = rest.rsplit("-", 1)
        loo[arm][seed][family] = both(run, family_classes(family))
    # S1 never sees attacks: its held-family score is its C1b score on the family's classes.
    for size in ("S", "M"):
        for run in sorted((args.study / "C1b").glob(f"S1-{size}-s[0-9]")):
            seed = run.name.rsplit("-", 1)[1]
            for family in FAMILIES:
                loo[f"S1-{size}"][seed][family] = both(run, family_classes(family))
    out["leave_one_family"] = {
        arm: {
            "selected_mean": float(
                np.mean([f["selected"] for s in seeds.values() for f in s.values()])
            ),
            "last_mean": float(np.mean([f["last"] for s in seeds.values() for f in s.values()])),
            "seeds": {s: v for s, v in seeds.items()},
        }
        for arm, seeds in sorted(loo.items())
    }

    def seen_last(arm):
        return [arms[arm][s]["last"] for s in sorted(arms[arm])]

    def loo_pairs(a, b):
        xs, ys = [], []
        for s in sorted(loo[a]):
            for fam in loo[a][s]:
                if s in loo[b] and fam in loo[b][s]:
                    xs.append(loo[a][s][fam]["last"])
                    ys.append(loo[b][s][fam]["last"])
        return paired(xs, ys)

    for a, b in (
        ("main-M", "S1-M"),
        ("main-M", "C-M"),
        ("main-M", "S1+score-M"),
        ("main-M", "main-S"),
        ("main-S", "S1-S"),
        ("main-M", "main-M-shuffled"),
        ("main-M-normalpack", "S1-M"),
    ):
        if a in arms and b in arms:
            out["paired_last"][f"seen: {a} minus {b}"] = paired(seen_last(a), seen_last(b))
    for a, b in (
        ("main-M", "S1-M"),
        ("main-M", "C-M"),
        ("main-M", "S1+score-M"),
        ("main-M", "main-S"),
    ):
        out["paired_last"][f"leave-one-family: {a} minus {b}"] = loo_pairs(a, b)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
