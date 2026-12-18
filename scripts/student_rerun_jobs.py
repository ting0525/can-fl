"""Write the 2.3-17 Student job list (name<TAB>[after=...<TAB>]command) for scripts/gpu_queue.py.

    python scripts/student_rerun_jobs.py packs   # pack preparation (per-message NLL, 3 sizes)
    python scripts/student_rerun_jobs.py seen    # 6 variants x 3 seeds
    python scripts/student_rerun_jobs.py loo     # 6 variants x 6 held-out families x 3 seeds
    python scripts/student_rerun_jobs.py ref     # final Student, 6 held-out families x 3 seeds
    python scripts/student_rerun_jobs.py extra   # new-fusion reruns of 2.3-12 (recordings), 2.3-13

Registered in docs/steps/2.3-17-student-rerun.md. Every run is the final Student (medium size,
schedule T, per-message 32-d features where the group distils features) with one change; the
checkpoint is chosen with the same rule as the final Student (development 10-class macro AUROC
of the percentile-fused score).

The held-out-family runs are trained on the Precision 7920 (RTX 2080 Ti), so `ref` retrains the
final Student's held-out-family runs on that card as the same-GPU reference (D39); see the
deviation section of the step document.
"""

import argparse
import os
from pathlib import Path

HOME = Path(os.environ.get("HOME", "/home/tim"))
RUNS = HOME / "data/can-fl/student-road/runs"
STUDY = RUNS / "student-fm-guided-20261129"
RR = RUNS / "student-rerun-20261219"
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
SIZES = (2048, 4096, 16384)
# variant: (group, feature distillation, pack folder, preparation job it waits for)
VARIANTS = {
    "score-only": ("score-only", False, STUDY / "K", None),
    "packfill": ("main+packfill", True, STUDY / "K", None),
    "dense": ("main-dense", True, STUDY / "K", "p-msgnll"),
    **{f"pack{n}": ("main", True, RR / f"packs/K-{n}", f"p-{n}") for n in SIZES},
}
# the final Student with nothing changed: same settings as its 2.3-12 held-out-family runs
REFERENCE = {"main": ("main", True, STUDY / "K", None)}


def env():
    code = Path(__file__).resolve().parents[1]
    return f"cd {code} && PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 {PYTHON}"


def line(name, command, after=None):
    return f"{name}\tafter={after}\t{command}" if after else f"{name}\t{command}"


def train(name, variant, seed, family=None):
    group, feat, packs, after = {**VARIANTS, **REFERENCE}[variant]
    pack = packs / (family or "all")
    stage = "loo-ref" if variant in REFERENCE else "loo" if family else "seen"
    parts = [
        env(),
        "-m canfl.student.fm_train",
        f"--group {group} --size M --seed {seed} --schedule T",
        f"--shared {SHARED} --calibration {CALIBRATION}",
        f"--pack {pack} --select-scale percentile",
        f"--out {RR / stage / name}",
    ]
    if feat:
        parts.append("--feat msg32")
    if family:
        parts.append(f"--held-family {family}")
    return line(name, " ".join(parts), after)


def packs():
    k = STUDY / "K"
    named = " ".join(str(k / n) for n in ("all", *FAMILIES))
    out = [
        line(
            "p-msgnll",
            f"{env()} -m canfl.student.fm_pack add-msg-nll "
            f"--union {k / 'message-nll-union.npz'} {named}",
        )
    ]
    for n in SIZES:
        dest = RR / f"packs/K-{n}"
        if n <= 8192:  # subsets of the 8,192-window packs: reuse their FM caches, no FM run
            cmd = f"{env()} -m canfl.student.fm_pack build --size {n} --from-cache {k} --out {dest}"
        else:
            cmd = (
                f"mkdir -p {dest.parent} && {env()} -m canfl.student.fm_pack build --size {n} "
                f"--score-cache {k / 'message-nll-union.npz'} --out {dest} "
                f"&& rm {dest / 'features-cache.npy'}"
            )
        out.append(line(f"p-{n}", cmd))
    return out


def extra():
    """Development-only reruns with the current default fusion (q_align_max), no training."""
    holdout = " ".join(str(p) for p in sorted((STUDY / "C2-rec").glob("holdout-*")))
    plan = RUNS / "road-student-followup-20261129/exp4/window-plan.json"
    return [
        line(
            "x-holdout-eval",
            f"{env()} -m canfl.student.fm_holdout evaluate --plan {plan} "
            f"--shared {STUDY / 'shared-holdout'} --runs {holdout} "
            f"--out {RR / 'C2-rec-eval-qalign'}",
        ),
        line(
            "x-syn-coolant",
            f"{env()} scripts/student_synthetic_coolant.py --out {RR / 'syn-coolant-qalign'}",
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("packs", "seen", "loo", "ref", "extra"))
    args = parser.parse_args()
    if args.stage == "packs":
        lines = packs()
    elif args.stage == "extra":
        lines = extra()
    elif args.stage == "seen":
        lines = [train(f"s-{v}-s{s}", v, s) for v in VARIANTS for s in SEEDS]
    elif args.stage == "ref":
        lines = [train(f"s-{f}-main-s{s}", "main", s, f) for s in SEEDS for f in FAMILIES]
    else:
        lines = [
            train(f"s-{f}-{v}-s{s}", v, s, f) for s in SEEDS for f in FAMILIES for v in VARIANTS
        ]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
