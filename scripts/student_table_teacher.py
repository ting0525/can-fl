"""Control for the Student retest: two counting tables teach the Student instead of the FM.

    PYTHONPATH=src:scripts python scripts/student_table_teacher.py fit      # count and align
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py packs    # packs, table scores
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py score    # the tables' own exam
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py jobs     # list for gpu_queue.py
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py models   # the 103 exam models
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py groups   # for student_gates.py
    PYTHONPATH=src:scripts python scripts/student_table_teacher.py inputs --name <model> --pack <..>

Registered in docs/steps/2.3-18-student-retest.md; ``2.3-18-exam-models.txt`` and
``2.3-18-groups.json`` in the same folder are the output of ``models`` and ``groups``.

``fit`` and ``score`` need the ROAD data; ``packs`` needs an existing knowledge-pack folder.
Nothing is overwritten. ``jobs`` prints two sections: seeds 3 and 4 of main, C, S1 and S1+score
with the settings of seeds 0-2 (2.3-12 C1b: ``student_fm_jobs.py c1b --feat msg32 --schedule T``;
checkpoint chosen with the percentile fusion, the default of ``fm_train`` at that time), and
S1+score taught by the tables (all families seen, and each family held out: seeds 0-4).
``jobs --smoke`` prints one 4-step trial per kind of job, written to ``demo-runs``.

Every job first runs ``inputs``, which writes the SHA-256 of all files the training reads to
``inputs/<model>.json`` (or compares them with that file, on a rerun); the training only starts
if that succeeds. ``student_retest_eval.py`` hashes the same files again before the exam.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import student_rerun_jobs as rr

from canfl.student import tables

ROOT = rr.RUNS / "student-retest-20261228"
TABLE = ROOT / "two-tables.npz"
PACKS = ROOT / "packs-two-tables"
TRAINED = ROOT / "runs"  # all 43 new models
SCORES = ROOT / "exam-two-tables"
INPUTS = ROOT / "inputs"  # what each new model was trained on, written before its training
TRIAL = rr.HOME / "data/can-fl/demo-runs/student-retest-smoke-20261228"
SOURCE_PACKS = rr.STUDY / "K"
OLD_LOCK = rr.RR / "test-20261219/lock.json"
NAME = "two-tables"
WINDOW = 128
# the frozen Teacher's training windows (public, normal) and what the tables must find in them
EXPECTED = {"windows": 28909, "pairs": 5838, "ids": 106, "values": 22562}
PACK_NAMES = ("all", *rr.FAMILIES)
SCORE_FIELDS = {"window_uid", "score_top5", "teacher_seen"}
CARRIED = (  # manifest entries that describe the windows, which do not change
    "kind",
    "held_family",
    "excluded_recordings",
    "pack_size",
    "pack_seed",
    "window_uid_sha256",
    "window_table_hash",
    "teacher_seen",
    "recordings",
    "evaluation_only_label_counts",
    "attack_windows_evaluation_only",
)
MORE_GROUPS = ("main", "C", "S1", "S1+score")
MORE_SEEDS = (3, 4)
ALL_SEEDS = (0, 1, 2, 3, 4)
SHARED_FILES = ("manifest.json", "local.npz", "dev.npz")
PACK_FILES = {  # what fm_train reads from the pack, by group; S1 has no pack
    "main": ("manifest.json", "windows.npz", "fm_scores.npz", "fm_feat_msg32.npz"),
    "C": ("manifest.json", "windows.npz", "labels.npz"),
    "S1": (),
    "S1+score": ("manifest.json", "windows.npz", "fm_scores.npz"),
}


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_calibration(digest):
    """The calibration file must be the one locked before the exam of 12/19."""
    lock = read_json(OLD_LOCK)
    if lock.get("partial", True):
        raise SystemExit(f"{OLD_LOCK} is a partial lock (smoke runs only)")
    if digest != lock["calibration_sha256"]:
        raise SystemExit("The calibration file differs from the one locked on 12/19")


def save_npz(path, **values):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def commit():
    from canfl.teacher import run  # imports torch

    return run.commit()


def check_counts(found):
    if found != EXPECTED:
        raise SystemExit(f"tables do not match the Teacher's training windows: {found} != expected")


def load_calibration(path):
    keys = ("window_uid", "can_id", "data", "label", "recording_group")
    with np.load(path, allow_pickle=False) as z:
        cal = {k: z[k] for k in keys}
    if not np.all(cal["label"] == 0):
        raise SystemExit("Calibration windows must be normal")
    manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    if tables.digest(cal["window_uid"]) != manifest["calibration_uid_sha256"]:
        raise SystemExit("Calibration windows differ from the registered manifest")
    return cal, manifest


# ---------- fit ----------


def raw_batches(context, ids):
    for first in range(0, len(ids), tables.BATCH):
        raw = context.raw(ids[first : first + tables.BATCH])
        yield raw["can_id"], raw["data"]


def fit(args):
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; tables are never overwritten")
    check_calibration(sha(args.calibration))
    from canfl.student import data  # imports torch

    context = data.RoadWindows.load()
    cal, manifest = load_calibration(args.calibration)
    if context.hash != manifest["window_table_hash"]:
        raise SystemExit("ROAD v2 window table changed")
    normal = np.flatnonzero(context.public_normal)
    counted = tables.count(raw_batches(context, normal))
    found = {"windows": len(normal), **counted.summary()}
    print(" ".join(f"{k}={v}" for k, v in found.items()), flush=True)
    check_counts(found)
    half_a, _ = tables.calibration_halves(len(cal["window_uid"]))
    alignment = tables.calibrate(counted, cal["can_id"][half_a], cal["data"][half_a])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        **found,
        "window_uid_sha256": tables.digest(normal),
        "window_table_hash": context.hash,
        "calibration_sha256": sha(args.calibration),
        "calibration_uid_sha256": manifest["calibration_uid_sha256"],
        "commit": commit(),
    }
    tables.save(args.out, counted, alignment, meta)
    print(f"{alignment}\nsaved {args.out} sha256={sha(args.out)}")


# ---------- packs ----------


def read_pack(folder, held_family, table_hash):
    """One source pack, checked against its own manifest and the tables."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        uids, ids, payload = z["window_uid"], z["can_id"], z["data"]
    with np.load(folder / "fm_scores.npz", allow_pickle=False) as z:
        if set(z.files) != SCORE_FIELDS:
            raise SystemExit(f"{folder}: unexpected fields in fm_scores.npz")
        score_uids, seen = z["window_uid"], z["teacher_seen"]
    with np.load(folder / "labels.npz", allow_pickle=False) as z:
        label_uids = z["window_uid"]
    if manifest["held_family"] != held_family:
        raise SystemExit(f"{folder}: manifest says held_family={manifest['held_family']}")
    if manifest["window_table_hash"] != table_hash:
        raise SystemExit(f"{folder}: pack and tables come from different window tables")
    if tables.digest(uids) != manifest["window_uid_sha256"]:
        raise SystemExit(f"{folder}: windows differ from the manifest")
    if not (np.array_equal(uids, score_uids) and np.array_equal(uids, label_uids)):
        raise SystemExit(f"{folder}: window order differs between files")
    return manifest, uids, ids, payload, seen


def make_packs(source, table_path, out, version):
    if out.exists():
        raise SystemExit(f"{out} exists; packs are never overwritten")
    counted, alignment, meta = tables.load(table_path)
    table_sha = sha(table_path)
    ready = []
    for name in PACK_NAMES:  # check and score every pack before anything is written
        folder = source / name
        held = None if name == "all" else name
        manifest, uids, ids, payload, seen = read_pack(folder, held, meta["window_table_hash"])
        both = tables.scores(counted, alignment, ids, payload)["both"].astype(np.float32)
        if not np.isfinite(both).all() or not both.std() > 0:
            raise SystemExit(f"{folder}: table scores are not usable as a distillation target")
        ready.append((name, folder, manifest, uids, both, seen))
    for name, folder, manifest, uids, both, seen in ready:
        dest = out / name
        dest.mkdir(parents=True)
        for file in ("windows.npz", "labels.npz"):
            shutil.copyfile(folder / file, dest / file)
        save_npz(dest / "fm_scores.npz", window_uid=uids, score_top5=both, teacher_seen=seen)
        files = ("windows.npz", "labels.npz", "fm_scores.npz", "manifest.json")
        write_json(
            dest / "manifest.json",
            {
                **{k: manifest[k] for k in CARRIED if k in manifest},
                "score_source": "two tables (order and value), no FM",
                # fm_train copies fm_sha256 into each run's config: it names the score source
                "fm": NAME,
                "fm_sha256": table_sha,
                "table": str(table_path),
                "table_sha256": table_sha,
                "source_pack": str(folder),
                "source_pack_sha256": {file: sha(folder / file) for file in files},
                "source_fm": manifest["fm"],
                "source_fm_sha256": manifest["fm_sha256"],
                "commit": version,
                "scores_sha256": sha(dest / "fm_scores.npz"),
                "score_mean": float(both.mean()),
                "score_std": float(both.std()),
                "bytes": {f: (dest / f).stat().st_size for f in ("windows.npz", "fm_scores.npz")},
            },
        )
        print(f"{name}: {len(uids)} windows, score mean {both.mean():.4f} std {both.std():.4f}")


def packs(args):
    _, _, meta = tables.load(args.table)
    check_calibration(meta["calibration_sha256"])
    make_packs(args.source, args.table, args.out, commit())


# ---------- inputs ----------


def check_pack_files(folder, taught_by_tables, found, base):
    """The pack files must be the ones known when the new packs were made.

    The new packs carry the hash of their own scores and of the FM packs they were made from.
    """
    if taught_by_tables:
        manifest = read_json(folder / "manifest.json")
        want = {**manifest["source_pack_sha256"], "fm_scores.npz": manifest.get("scores_sha256")}
        skip = {"manifest.json"}
    else:
        made = base / PACKS.relative_to(rr.RUNS) / folder.name / "manifest.json"
        want = read_json(made)["source_pack_sha256"]
        skip = {"fm_feat_msg32.npz"}  # no earlier hash exists: it is only recorded
    wrong = [f for f in found if f not in skip and found[f] != want.get(f)]
    if wrong:
        raise ValueError(f"{folder}: {', '.join(wrong)} differ from the hashes in the new packs")


def describe_inputs(name, pack, base=rr.RUNS, digest=sha):
    """The files that the training of ``name`` reads, with their SHA-256.

    ``base`` is ``student-road/runs``. Raises ValueError, KeyError or OSError if
    anything is wrong.
    """
    known = {line.split("\t", 1)[0] for line in more_seed_jobs() + table_jobs(PACKS)}
    if name not in known:
        raise ValueError(f"{name} is not one of the {len(known)} registered models")
    group, _, _, taught_by_tables = model_table()[name]
    if (pack is None) != (not PACK_FILES[group]):
        raise ValueError(f"{name}: a pack is needed exactly for groups that learn from one")
    shared = base / rr.SHARED.relative_to(rr.RUNS)
    paths = {"calibration": base / rr.CALIBRATION.relative_to(rr.RUNS)}
    paths |= {f"shared/{f}": shared / f for f in SHARED_FILES}
    paths |= {f"pack/{f}": Path(pack) / f for f in PACK_FILES[group]}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    if pack is not None:
        found = {f: files[f"pack/{f}"]["sha256"] for f in PACK_FILES[group]}
        check_pack_files(Path(pack), taught_by_tables, found, base)
    return {"name": name, "group": group, "pack": pack and str(pack), "files": files}


def inputs(args):
    """Write down what one training is about to read, or compare with what was written before."""
    try:
        found = describe_inputs(args.name, args.pack)
    except (ValueError, KeyError, OSError) as e:
        raise SystemExit(f"inputs of {args.name}: {e}") from e
    check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if read_json(path) != found:
            raise SystemExit(f"{path}: the inputs changed since they were written down")
        print(f"{args.name}: inputs unchanged", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.unlink(missing_ok=True)
    write_json(partial, found)
    os.replace(partial, path)
    print(f"{args.name}: wrote {path}", flush=True)


# ---------- score ----------


def write_scores(out, counted, alignment, calibration, parts, recordings, info):
    """Save the tables' scores in the layout of student_retest_eval.py (one model, "head" only).

    ``windows.npz`` is identical to the one of the Students, and ``result.json`` names the single
    run, so that ``student_gates.py`` reads this folder next to theirs.

    ``calibration`` holds can_id, data, recording_group; ``parts`` maps "dev" and "test" to uid,
    can_id, data, label, recording, bench; ``recordings`` maps a name to (can_id, data) tiles.
    """

    def head(ids, payload):
        return tables.scores(counted, alignment, ids, payload)["both"].astype(np.float32)

    half_a, half_b = tables.calibration_halves(len(calibration["can_id"]))
    saved = {}
    for name, half in (("cal_a", half_a), ("cal_b", half_b)):
        saved[f"{name}|head"] = head(calibration["can_id"][half], calibration["data"][half])
    for name, part in parts.items():
        saved[f"{name}|head"] = head(part["can_id"], part["data"])
    for name, (ids, payload) in recordings.items():
        saved[f"rec|{name}|head"] = head(ids, payload)
    (out / "scores").mkdir(parents=True)
    save_npz(
        out / "windows.npz",
        **{f"{p}_uid": v["uid"] for p, v in parts.items()},
        **{f"{p}_label": v["label"] for p, v in parts.items()},
        **{f"{p}_recording": v["recording"] for p, v in parts.items()},
        **{f"{p}_bench": v["bench"] for p, v in parts.items()},
        cal_a_recording=np.asarray(calibration["recording_group"])[half_a].astype(str),
        cal_b_recording=np.asarray(calibration["recording_group"])[half_b].astype(str),
    )
    save_npz(out / "scores" / f"{NAME}.npz", **saved)
    # same content as the scores.json of student_retest_eval.py: {model: sha256}
    write_json(out / "scores.json", {NAME: sha(out / "scores" / f"{NAME}.npz")})
    run = {"group": NAME, "size": None, "seed": None, "held_family": None}
    write_json(out / "result.json", {**info, "runs": {NAME: run}})


def score(args):
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; scores are never overwritten")
    check_calibration(sha(args.calibration))
    import student_fm_test as sft  # imports torch

    from canfl.student import data
    from canfl.teacher import capture

    counted, alignment, meta = tables.load(args.table)
    context = data.RoadWindows.load()
    cal, manifest = load_calibration(args.calibration)
    if not context.hash == manifest["window_table_hash"] == meta["window_table_hash"]:
        raise SystemExit("ROAD v2 window table differs between data, manifest and tables")
    if sha(args.calibration) != meta["calibration_sha256"]:
        raise SystemExit("The tables were aligned on a different calibration file")
    for part, ids in (("dev", context.dev), ("test", context.test)):
        if data.uid_digest(ids) != manifest[f"{part}_uid_sha256"]:
            raise SystemExit(f"{part} windows differ from the registered manifest")
    # --smoke: the "test" slot holds the development windows again (no test window is read)
    chosen = {"dev": context.dev, "test": context.dev if args.smoke else context.test}
    dyno = np.array([getattr(s, "dyno", False) is True for s in context.segments])
    parts = {}
    for part, ids in chosen.items():
        raw = context.raw(ids)
        label = context.table["label"][ids]
        parts[part] = {
            "uid": ids,
            "can_id": raw["can_id"],
            "data": raw["data"],
            "label": label,
            "recording": context.recordings[ids].astype(str),
            "bench": (label == 0) & dyno[context.table["seg"][ids]],
        }
    recordings = {}
    for name, v in sorted(sft.masquerade_recordings(context).items()):
        if args.smoke and v["part"] == "test":
            continue
        frames = context.segments[v["seg"]].frames
        starts = capture.tile(len(frames), WINDOW)
        recordings[name] = tuple(
            np.stack([getattr(frames, key)[st : st + WINDOW] for st in starts])
            for key in ("can_id", "data")
        )
    info = {
        "table_sha256": sha(args.table),
        "calibration_sha256": meta["calibration_sha256"],
        "window_table_hash": context.hash,
        "smoke": args.smoke,
        "commit": commit(),
    }
    write_scores(args.out, counted, alignment, cal, parts, recordings, info)
    print(f"saved {args.out}")


# ---------- jobs ----------


def train_line(name, group, seed, *, pack=None, family=None, trial=False):
    """``inputs`` && training. A trial is the same, but 4 steps and in another folder."""
    record = f"{rr.env()} scripts/student_table_teacher.py inputs --name {name}"
    parts = [
        rr.env(),
        "-m canfl.student.fm_train",
        f"--group {group} --size M --seed {seed} --schedule T",
        f"--shared {rr.SHARED} --calibration {rr.CALIBRATION}",
        f"--out {(TRIAL if trial else TRAINED) / name}",
    ]
    if group == "main":
        parts.append("--feat msg32")
    if pack:
        parts.append(f"--pack {pack}")
        record += f" --pack {pack}"
    if family:
        parts.append(f"--held-family {family}")
    parts.append("--select-scale percentile")
    if trial:
        parts.append("--smoke")
        record += f" --to {TRIAL / 'inputs'}"
    return rr.line(name, f"{record} && {' '.join(parts)}")


def more_seed_jobs(trial=False):
    return [
        train_line(
            f"{group}-M-s{s}",
            group,
            s,
            pack=None if group == "S1" else SOURCE_PACKS / "all",
            trial=trial,
        )
        for s in MORE_SEEDS
        for group in MORE_GROUPS
    ]


def table_jobs(packs_dir, trial=False):
    seen = [
        train_line(f"tables-S1+score-M-s{s}", "S1+score", s, pack=packs_dir / "all", trial=trial)
        for s in ALL_SEEDS
    ]
    held = [
        train_line(
            f"{family}-tables-S1+score-M-s{s}",
            "S1+score",
            s,
            pack=packs_dir / family,
            family=family,
            trial=trial,
        )
        for s in ALL_SEEDS
        for family in rr.FAMILIES
    ]
    return seen + held


def trial_jobs(packs_dir):
    """One 4-step trial per kind of job."""
    taught = table_jobs(packs_dir, trial=True)
    kinds = more_seed_jobs(trial=True)[: len(MORE_GROUPS)]
    return [*kinds, taught[0], taught[len(ALL_SEEDS)]]


def relative(path):
    return path.relative_to(rr.RUNS).as_posix()


def model_table():
    """{folder name: (group, seed, held-out family, taught by the tables)}, written out in full.

    Names are looked up here and never taken apart: "main-dense" must not be read as "dense", nor
    "T-S1+dense-held-..." as anything of 2.3-18. A name that is not listed is unknown.
    """
    out = {}
    for s in ALL_SEEDS:
        out |= {f"{group}-M-s{s}": (group, s, None, False) for group in MORE_GROUPS}
        out[f"tables-S1+score-M-s{s}"] = ("S1+score", s, None, True)
        for family in rr.FAMILIES:
            out |= {f"{family}-{g}-M-s{s}": (g, s, family, False) for g in ("S1+score", "main")}
            out[f"{family}-tables-S1+score-M-s{s}"] = ("S1+score", s, family, True)
    return out


def exam_models():
    """Every Student of the exam, relative to ``student-road/runs``: 43 new, then 60 old ones."""
    new = [line.split("\t", 1)[0] for line in more_seed_jobs() + table_jobs(PACKS)]
    old = [
        f"{family}-{group}-M-s{s}"
        for group in ("S1+score", "main")
        for family in rr.FAMILIES
        for s in ALL_SEEDS
    ]
    return [relative(TRAINED / n) for n in new] + [relative(rr.STUDY / "C2-loo" / n) for n in old]


def gate_groups():
    """Which runs belong to which group of ``student_gates.py judge``."""

    def rows(name):
        folder = {s: rr.STUDY / "C1b" for s in rr.SEEDS} | dict.fromkeys(MORE_SEEDS, TRAINED)
        return [{"seed": s, "run": relative(folder[s] / f"{name}-M-s{s}")} for s in ALL_SEEDS]

    taught = [{"seed": s, "run": relative(TRAINED / f"tables-S1+score-M-s{s}")} for s in ALL_SEEDS]
    groups = {name: {"runs": rows(name)} for name in MORE_GROUPS}
    groups["tables-S1+score"] = {"scores": ["fill", "head"], "runs": taught}
    groups[NAME] = {"scores": ["head"], "no_seed": True, "runs": [{"run": NAME}]}
    # the three roles of the four gates; main is trained and scored too, but only reported
    return {"gates": {"teacher": "S1+score", "labels": "C", "none": "S1"}, "groups": groups}


def models(args):
    print("\n".join(exam_models()))


def groups(args):
    print(json.dumps(gate_groups(), ensure_ascii=False, indent=1))


def jobs(args):
    if args.smoke:
        print("\n".join(trial_jobs(args.packs)))
        return
    lines = []
    if args.section in (None, "seeds"):
        lines += more_seed_jobs()
    if args.section in (None, "tables"):
        lines += table_jobs(args.packs)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    f = ops.add_parser("fit")
    f.add_argument("--calibration", type=Path, default=rr.CALIBRATION)
    f.add_argument("--out", type=Path, default=TABLE)
    p = ops.add_parser("packs")
    p.add_argument("--source", type=Path, default=SOURCE_PACKS, help="folder with all + families")
    p.add_argument("--table", type=Path, default=TABLE)
    p.add_argument("--out", type=Path, default=PACKS)
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True, help="one of the 43 new models")
    i.add_argument("--pack", type=Path)
    i.add_argument("--to", type=Path, default=INPUTS, help="folder of the written hashes")
    s = ops.add_parser("score")
    s.add_argument("--table", type=Path, default=TABLE)
    s.add_argument("--calibration", type=Path, default=rr.CALIBRATION)
    s.add_argument("--out", type=Path, default=SCORES)
    s.add_argument("--smoke", action="store_true", help="development windows only (dry run)")
    j = ops.add_parser("jobs")
    j.add_argument("section", nargs="?", choices=("seeds", "tables"), help="default: both")
    j.add_argument("--packs", type=Path, default=PACKS)
    j.add_argument("--smoke", action="store_true", help="one 4-step trial per kind of job")
    ops.add_parser("models")
    ops.add_parser("groups")
    args = parser.parse_args()
    run = {"fit": fit, "packs": packs, "score": score, "jobs": jobs}
    run |= {"models": models, "groups": groups, "inputs": inputs}
    run[args.op](args)


if __name__ == "__main__":
    main()
