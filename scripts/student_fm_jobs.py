"""Write the 2.3-11 job lists (name<TAB>command) for scripts/student_fm_queue.py on host 2.

    python scripts/student_fm_jobs.py c1a1 > ~/jobs-fmg/c1a1.tsv
    python scripts/student_fm_jobs.py c1a2 --feat win64 > ~/jobs-fmg/c1a2.tsv
    python scripts/student_fm_jobs.py c1b --feat win64 --schedule T > ~/jobs-fmg/c1b.tsv
    python scripts/student_fm_jobs.py c1c --feat win64 --schedule T --size M > ...
    python scripts/student_fm_jobs.py c2loo --feat win64 --schedule T --size M > ...
    python scripts/student_fm_jobs.py c2rec --feat win64 --schedule T --size M > ...

Decisions (feature version, schedule, size) are filled in from the registered rules after each
stage; the generator only writes the registered grid.
"""

import argparse
import os
from pathlib import Path

HOME = Path(os.environ.get("HOME", "/home/tim"))
RUNS = HOME / "data/can-fl/student-road/runs"
STUDY = RUNS / "student-fm-guided-20261129"
SHARED = RUNS / "road-student-followup-20261129/exp3/shared"
CALIBRATION = RUNS / "road-student-d25-20261129/shared/calibration.npz"
PYTHON = HOME / "can-fl/.venv/bin/python"
SEEDS = (0, 1, 2)
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
HOLDOUT = (
    "ambient_dyno_drive_benign_anomaly",
    "ambient_dyno_drive_extended_short",
    "ambient_highway_street_driving_long",
    "ambient_dyno_drive_extended_long",
)


def job(name, stage, group, size, seed, *, feat=None, schedule="J", pack=None, extra="", **paths):
    code = Path(__file__).resolve().parents[1]
    shared = paths.get("shared", SHARED)
    calibration = paths.get("calibration", CALIBRATION)
    parts = [
        f"cd {code} && PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 {PYTHON}",
        "-m canfl.student.fm_train",
        f"--group {group} --size {size} --seed {seed} --schedule {schedule}",
        f"--shared {shared} --calibration {calibration}",
        f"--out {STUDY / stage / name}",
    ]
    if feat:
        parts.append(f"--feat {feat}")
    if pack:
        parts.append(f"--pack {pack}")
    if extra:
        parts.append(extra)
    return f"{name}\t{' '.join(parts)}"


def needs_pack(group):
    return group in ("S1+score", "S1+feat", "main", "C")


def needs_feat(group):
    return group in ("S1+feat", "main")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("c1a1", "c1a2", "c1b", "c1c", "c2loo", "c2rec", "ctrl"))
    parser.add_argument("--feat", choices=("msg32", "win64"))
    parser.add_argument("--schedule", choices=("J", "T"))
    parser.add_argument("--size", choices=("S", "M"))
    parser.add_argument("--groups", help="comma-separated subset of the c2loo/c2rec groups")
    parser.add_argument("--seeds", help="comma-separated seeds for c2loo (default 0,1,2)")
    args = parser.parse_args()
    picked = tuple(args.groups.split(",")) if args.groups else None
    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else SEEDS
    full = STUDY / "K/all"
    lines = []
    if args.stage == "c1a1":
        for feat in ("msg32", "win64"):
            for s in SEEDS:
                lines.append(
                    job(f"S1+feat-M-{feat}-s{s}", "C1a", "S1+feat", "M", s, feat=feat, pack=full)
                )
    elif args.stage == "c1a2":
        for schedule in ("J", "T"):
            for s in SEEDS:
                name = f"main-M-{args.feat}-{schedule}-s{s}"
                lines.append(
                    job(name, "C1a", "main", "M", s, feat=args.feat, schedule=schedule, pack=full)
                )
    elif args.stage == "c1b":
        for size in ("S", "M"):
            for group in ("S1", "S1+score", "S1+feat", "main", "C"):
                for s in SEEDS:
                    feat = args.feat if needs_feat(group) else None
                    lines.append(
                        job(
                            f"{group}-{size}-s{s}",
                            "C1b",
                            group,
                            size,
                            s,
                            feat=feat,
                            schedule=args.schedule,
                            pack=full if needs_pack(group) else None,
                        )
                    )
        for s in SEEDS:
            lines.append(job(f"LSTM-S-s{s}", "C1b", "LSTM", "S", s))
    elif args.stage == "c1c":
        for s in SEEDS:
            lines.append(
                job(
                    f"main-P0-{args.size}-s{s}",
                    "C1c",
                    "main",
                    args.size,
                    s,
                    feat=args.feat,
                    schedule=args.schedule,
                    pack=STUDY / "K-P0/P0",
                )
            )
    elif args.stage == "c2loo":
        for family in FAMILIES:
            for group in picked or ("main", "S1+score", "C"):
                for s in seeds:
                    lines.append(
                        job(
                            f"{family}-{group}-{args.size}-s{s}",
                            "C2-loo",
                            group,
                            args.size,
                            s,
                            feat=args.feat if needs_feat(group) else None,
                            schedule=args.schedule,
                            pack=STUDY / "K" / family,
                            extra=f"--held-family {family}",
                        )
                    )
    elif args.stage == "ctrl":
        # Change 4 controls at the selected size: FM targets detached from their windows
        # (fixed permutation seed 2313), and a pack drawn from normal recordings only.
        for s in SEEDS:
            lines.append(
                job(
                    f"main-{args.size}-shuffled-s{s}",
                    "C3-ctrl",
                    "main",
                    args.size,
                    s,
                    feat=args.feat,
                    schedule=args.schedule,
                    pack=full,
                    extra="--shuffle-targets 2313",
                )
            )
            lines.append(
                job(
                    f"main-{args.size}-normalpack-s{s}",
                    "C3-ctrl",
                    "main",
                    args.size,
                    s,
                    feat=args.feat,
                    schedule=args.schedule,
                    pack=STUDY / "K-normal/normal",
                )
            )
    else:
        holdout = STUDY / "shared-holdout"
        for group in picked or ("main", "S1"):
            for s in SEEDS:
                lines.append(
                    job(
                        f"holdout-{group}-{args.size}-s{s}",
                        "C2-rec",
                        group,
                        args.size,
                        s,
                        feat=args.feat if needs_feat(group) else None,
                        schedule=args.schedule,
                        pack=STUDY / "K-holdout/holdout" if needs_pack(group) else None,
                        extra="--exclude-dev-recordings " + " ".join(HOLDOUT),
                        shared=holdout,
                        calibration=holdout / "calibration.npz",
                    )
                )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
