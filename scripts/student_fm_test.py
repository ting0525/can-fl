"""2.3-14: centralized FM-guided Students on the ROAD v2 test set, once (pre-registered).

Two operations:

- ``freeze``: before any test score exists, write ``lock.json`` with the SHA-256 of every
  selected checkpoint, its config and metrics, the calibration file, the Teacher reference, the
  ROAD metadata and this script, plus the test window digest. It re-derives each selected step
  from the stored development history with the registered rule and refuses on any mismatch.
  No model is loaded and no test window is scored.
- ``run``: verify every hash in the lock, then score once and write the output directory (it
  refuses to run if the directory exists). Scores: the registered fused score (fill and head as
  calibration-half-A percentiles, max; mean as secondary), threshold = q99 of half B.
  Outputs: test-window metrics per run, held-family results for the leave-one-family runs,
  Moriano JISA 2026 rules on whole masquerade recordings for the core runs, per-window scores,
  and a summary with seed means, paired differences and the two registered checks.

    PYTHONPATH=src:scripts python scripts/student_fm_test.py freeze --out <dir>/lock.json
    PYTHONPATH=src:scripts python scripts/student_fm_test.py run \\
        --lock <dir>/lock.json --out <dir>/result [--smoke]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import teacher_road_lit_eval as lit
import torch
from sklearn.metrics import roc_auc_score

from canfl.student import data, fm_holdout, fm_train
from canfl.student.model import Windows
from canfl.teacher import capture, road, screen

HOME = Path.home() / "data" / "can-fl"
STUDY = HOME / "student-road/runs/student-fm-guided-20261129"
D25 = HOME / "student-road/runs/road-student-d25-20261129"
CAL = D25 / "shared/calibration.npz"
D25_MANIFEST = D25 / "shared/manifest.json"
VOCAB_MANIFEST = STUDY.parent / "road-student-followup-20261129/exp3/shared/manifest.json"
TEACHER_REF = D25 / "teacher-test-reference.npz"
TEACHER_REF_JSON = D25 / "teacher-test-reference.json"
META = HOME / "raw/road/road/attacks/capture_metadata.json"

CORE = ("S1", "S1+score", "S1+feat", "main", "C")
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
LOO_SEEDS = {"main": (0, 1, 2, 3, 4), "S1+score": (0, 1, 2, 3, 4), "C": (0, 1, 2)}
TEACHER_GAP = 0.011  # 2.3-11 check 2: the Teacher's development-to-test drop
GRID = [(w, dl) for w in range(50, 401, 50) for dl in range(10, w + 1, 10)]
T975 = {2: 4.302653, 4: 2.776445}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def planned_runs():
    runs = [(f"C1b/{g}-M-s{s}", g, s, None) for g in CORE for s in (0, 1, 2)]
    for fam in FAMILIES:
        for g, seeds in LOO_SEEDS.items():
            runs += [(f"C2-loo/{fam}-{g}-M-s{s}", g, s, fam) for s in seeds]
    return runs


def coolant(name):
    return "max_engine_coolant_temp" in name


def masquerade_recordings(context):
    out = {}
    for i, s in enumerate(context.segments):
        if not s.kind.startswith("masq_"):
            continue
        name = s.name.split("#")[0]
        if name in out or not s.name.endswith("#0"):
            raise SystemExit(f"{s.name}: expected one whole-recording segment per masquerade")
        parts = set(context.table["part"][context.table["seg"] == i].tolist())
        if len(parts) != 1:
            raise SystemExit(f"{name}: windows in several parts {parts}")
        out[name] = {"seg": i, "kind": s.kind, "part": parts.pop()}
    return out


def freeze(args):
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a lock is written once")
    context = data.RoadWindows.load()
    d25 = json.loads(D25_MANIFEST.read_text(encoding="utf-8"))
    if data.uid_digest(context.test) != d25["test_uid_sha256"]:
        raise SystemExit("Test window order differs from the registered manifest")
    if context.hash != d25["window_table_hash"]:
        raise SystemExit("ROAD v2 window table changed")
    with np.load(CAL) as cal:
        cal_uids = cal["window_uid"]
    if data.uid_digest(cal_uids) != d25["calibration_uid_sha256"]:
        raise SystemExit("Calibration windows differ from the registered manifest")
    locked = []
    for rel, group, seed, fam in planned_runs():
        path = STUDY / rel
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        got = (config["group"], config["size"], config["seed"], config["held_family"])
        if got != (group, "M", seed, fam) or config["smoke"]:
            raise SystemExit(f"{rel}: unexpected configuration {got}")
        if len(config["commit"]) != 40:
            raise SystemExit(f"{rel}: no committed source version")
        dev = metrics["development"]
        step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
        if step != metrics["selected_step"]:
            raise SystemExit(f"{rel}: selected step does not follow the registered rule")
        locked.append(
            {
                "run": rel,
                "group": group,
                "seed": seed,
                "held_family": fam,
                "step": step,
                "train_commit": config["commit"],
                "pack_uid_sha256": config.get("pack_uid_sha256"),
                "config_sha256": sha(path / "config.json"),
                "metrics_sha256": sha(path / "metrics.json"),
                "checkpoint_sha256": sha(path / f"step-{step}.pt"),
            }
        )
    masq = masquerade_recordings(context)
    lock = {
        "step": "2.3-14",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script_sha256": sha(__file__),
        "window_table_hash": context.hash,
        "test_uid_sha256": d25["test_uid_sha256"],
        "test_windows": len(context.test),
        "calibration_sha256": sha(CAL),
        "calibration_uid_sha256": d25["calibration_uid_sha256"],
        "vocab_manifest_sha256": sha(VOCAB_MANIFEST),
        "teacher_reference_sha256": sha(TEACHER_REF),
        "teacher_reference_json_sha256": sha(TEACHER_REF_JSON),
        "metadata_sha256": sha(META),
        "masquerade_recordings": {k: v["part"] for k, v in sorted(masq.items())},
        "runs": locked,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    parts = {}
    for v in masq.values():
        parts[v["part"]] = parts.get(v["part"], 0) + 1
    print(f"locked {len(locked)} checkpoints; masquerade recordings by part {parts}")


def class_metrics(score, labels, normal, q, bench=None):
    per = {}
    for k, name in road.ATTACKS.items():
        m = labels == k
        if m.any():
            per[name] = {
                "n": int(m.sum()),
                "auc": float(screen._auc(score[normal], score[m])),
                "tpr": float((score[m] > q).mean()),
            }
            if bench is not None:
                per[name]["auc_vs_dyno_normal"] = float(screen._auc(score[bench], score[m]))

    def avg(keep):
        return float(np.mean([v["auc"] for n, v in per.items() if keep(n)]))

    attack = labels > 0
    return {
        "macro10": avg(lambda n: not coolant(n)),
        "macro12": avg(lambda n: True),
        "masq5": avg(lambda n: n.startswith("masq_")),
        "masq4": avg(lambda n: n.startswith("masq_") and not coolant(n)),
        "pooled": float(screen._auc(score[normal], score[attack])),
        "fpr": float((score[normal] > q).mean()),
        "tpr": float((score[attack] > q).mean()),
        "dyno_macro10": None
        if bench is None
        else float(np.mean([v["auc_vs_dyno_normal"] for n, v in per.items() if not coolant(n)])),
        "per_class": per,
    }


def family_result(per, fam):
    names = [n for n in per if n.removeprefix("masq_") == fam]
    return {
        "classes": names,
        "auc": float(np.mean([per[n]["auc"] for n in names])),
        "tpr": float(np.mean([per[n]["tpr"] for n in names])),
    }


def moriano_aucs(t, x, a, b, how):
    rmax = lit.RangeMax(x) if how == "max" else None
    aucs = np.full(len(GRID), np.nan)
    for g, (w, dl) in enumerate(GRID):
        ws, we, lab = lit.moriano_windows(t[-1], a, b, w, dl)
        lo = np.searchsorted(t, ws, "left")
        hi = np.searchsorted(t, we, "right")
        s = lit.range_reduce(x, lo, hi, how, rmax)
        ok = ~np.isnan(s)
        if lab[ok].min() != lab[ok].max():
            aucs[g] = roc_auc_score(lab[ok], s[ok])
    return aucs


def whole_recordings(context, vocab, skip_part=None):
    meta = json.loads(META.read_text(encoding="utf-8"))
    out = {}
    for name, v in sorted(masquerade_recordings(context).items()):
        if v["part"] == skip_part:
            continue
        seg = context.segments[v["seg"]]
        starts = capture.tile(len(seg.frames), data.WINDOW)
        frames = [seg.frames[st : st + data.WINDOW] for st in starts]
        raw = {"window_uid": np.arange(len(starts))}
        for key in data.WINDOW_FIELDS[:-1]:
            raw[key] = np.stack([getattr(f, key) for f in frames])
        raw["gap_ms"] = np.stack([seg.gaps[st : st + data.WINDOW] for st in starts])
        t = seg.frames.ts - seg.frames.ts[0]
        a, b = meta[name]["injection_interval"]
        out[name] = {**v, "starts": starts, "win": data.encode(raw, vocab), "t": t, "a": a, "b": b}
    return out


def per_message(n, starts, scores):
    out = np.full(n, np.nan)
    for st, v in zip(starts[::-1], scores[::-1], strict=True):  # overlap keeps the earlier tile
        out[st : st + data.WINDOW] = v
    return out


def verify(lock):
    if sha(__file__) != lock["script_sha256"]:
        raise SystemExit("This script changed after locking")
    for path, key in (
        (CAL, "calibration_sha256"),
        (VOCAB_MANIFEST, "vocab_manifest_sha256"),
        (TEACHER_REF, "teacher_reference_sha256"),
        (TEACHER_REF_JSON, "teacher_reference_json_sha256"),
        (META, "metadata_sha256"),
    ):
        if sha(path) != lock[key]:
            raise SystemExit(f"{path} changed after locking")
    for r in lock["runs"]:
        path = STUDY / r["run"]
        for f, key in (
            ("config.json", "config_sha256"),
            ("metrics.json", "metrics_sha256"),
            (f"step-{r['step']}.pt", "checkpoint_sha256"),
        ):
            if sha(path / f) != r[key]:
                raise SystemExit(f"{r['run']}/{f} changed after locking")


def run(args):
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    verify(lock)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; the test is run once")
    t0 = time.time()
    device = torch.device("cuda")
    context = data.RoadWindows.load()
    if context.hash != lock["window_table_hash"]:
        raise SystemExit("ROAD v2 window table changed after locking")
    if data.uid_digest(context.test) != lock["test_uid_sha256"]:
        raise SystemExit("Test window order changed after locking")
    vocab = np.asarray(json.loads(VOCAB_MANIFEST.read_text(encoding="utf-8"))["id_vocab"])
    cal, cal_raw = fm_train.load_windows(CAL, vocab, ("label", "recording_group"))
    if not np.all(cal_raw["label"] == 0):
        raise SystemExit("Calibration windows must be normal")
    ha, hb = fm_train.calibration_halves(len(cal.ids))
    cal_a = Windows(*(x[ha] for x in cal))
    cal_b = Windows(*(x[hb] for x in cal))
    if args.smoke:
        # Dry run on the development windows: same code, no test window and no test recording.
        manifest = json.loads(D25_MANIFEST.read_text(encoding="utf-8"))
        if data.uid_digest(context.dev) != manifest["dev_uid_sha256"]:
            raise SystemExit("Development windows differ from the registered manifest")
        ids = context.dev
    else:
        ids = context.test
    labels = context.table["label"][ids]
    normal = labels == 0
    dyno_seg = np.array([getattr(s, "dyno", False) is True for s in context.segments])
    bench = normal & dyno_seg[context.table["seg"][ids]]
    test = data.encode(context.raw(ids), vocab)
    out = {"lock_sha256": sha(args.lock), "smoke": args.smoke, "teacher": None, "runs": {}}
    if not args.smoke:
        with np.load(TEACHER_REF) as tr:
            if tr["teacher_sha256"].item() != data.TEACHER_SHA256:
                raise SystemExit("Teacher reference does not match the distilled Teacher")
            np.testing.assert_array_equal(tr["window_uid"], ids)
            np.testing.assert_array_equal(tr["labels"], labels)
            teacher_scores = tr["score_top5"]
        teacher_q = json.loads(TEACHER_REF_JSON.read_text(encoding="utf-8"))["q99"]
        out["teacher"] = class_metrics(teacher_scores, labels, normal, teacher_q, bench)
    recs = whole_recordings(context, vocab, skip_part="test" if args.smoke else None)
    args.out.mkdir(parents=True)
    (args.out / "scores").mkdir()
    print(f"ready {time.time() - t0:.0f}s; {len(lock['runs'])} runs", flush=True)
    for r in lock["runs"]:
        path = STUDY / r["run"]
        model, _, head = fm_holdout.load_model(path, vocab, device)
        ca = fm_train.score_windows(model, cal_a, device, head)
        cb = fm_train.score_windows(model, cal_b, device, head)
        sc = fm_train.score_windows(model, test, device, head)
        res = {"group": r["group"], "seed": r["seed"], "held_family": r["held_family"]}
        saved = {"window_uid": ids, "labels": labels, **sc}
        for how in ("max", "mean"):
            fused = fm_train.fuse(ca, sc, how)
            q = float(np.quantile(fm_train.fuse(ca, cb, how), 0.99))
            res[how] = {"q99": q, **class_metrics(fused, labels, normal, q, bench)}
            saved[f"fused_{how}"] = fused
        res["components"] = {
            k: class_metrics(v, labels, normal, float(np.quantile(cb[k], 0.99)))
            for k, v in sc.items()
        }
        if r["held_family"]:
            res["held"] = family_result(res["max"]["per_class"], r["held_family"])
        else:
            mor = {}
            for name, rec in recs.items():
                rs = fm_train.score_windows(model, rec["win"], device, head)
                fused = fm_train.fuse(ca, rs)
                x = per_message(len(rec["t"]), rec["starts"], fused)
                row = {"part": rec["part"], "kind": rec["kind"]}
                for how in ("max", "mean"):
                    aucs = moriano_aucs(rec["t"], x, rec["a"], rec["b"], how)
                    row[how] = {
                        "mean": float(np.nanmean(aucs)),
                        "max": float(np.nanmax(aucs)),
                        "min": float(np.nanmin(aucs)),
                    }
                mor[name] = row
                saved[f"moriano|{name}|fused"] = fused
            res["moriano"] = mor
        out["runs"][r["run"]] = res
        np.savez_compressed(args.out / "scores" / f"{r['run'].replace('/', '__')}.npz", **saved)
        print(
            f"{r['run']}: macro10={res['max']['macro10']:.4f} "
            f"masq5={res['max']['masq5']:.4f} {time.time() - t0:.0f}s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    out["summary"] = summarize(out, "val" if args.smoke else "test")
    out["seconds"] = time.time() - t0
    (args.out / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"done {out['seconds']:.0f}s", flush=True)


def stats(values):
    v = np.asarray(values, float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else None
    return {"mean": float(v.mean()), "sd": sd, "n": len(v), "values": v.tolist()}


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    half = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)]}


def summarize(out, main_part):
    runs = out["runs"]
    core = {}
    for g in CORE:
        rows = [runs[f"C1b/{g}-M-s{s}"] for s in (0, 1, 2)]
        core[g] = {
            k: stats([r["max"][k] for r in rows])
            for k in ("macro10", "macro12", "masq5", "masq4", "pooled", "fpr", "tpr")
        }
        core[g]["per_class"] = {
            n: {
                "auc": stats([r["max"]["per_class"][n]["auc"] for r in rows]),
                "tpr": stats([r["max"]["per_class"][n]["tpr"] for r in rows]),
            }
            for n in rows[0]["max"]["per_class"]
        }
        m13 = {}
        for name in rows[0]["moriano"]:
            m13[name] = {
                "part": rows[0]["moriano"][name]["part"],
                "kind": rows[0]["moriano"][name]["kind"],
                "max": stats([r["moriano"][name]["max"]["mean"] for r in rows]),
                "mean": stats([r["moriano"][name]["mean"]["mean"] for r in rows]),
            }
        core[g]["moriano"] = m13
        test5 = [n for n, v in m13.items() if v["part"] == main_part]
        core[g]["moriano_main_part"] = main_part
        core[g]["moriano_main_max"] = stats(
            [np.mean([r["moriano"][n]["max"]["mean"] for n in test5]) for r in rows]
        )
    pairs = {}
    for other in ("S1", "S1+score", "S1+feat", "C"):
        a = [runs[f"C1b/main-M-s{s}"]["max"] for s in (0, 1, 2)]
        b = [runs[f"C1b/{other}-M-s{s}"]["max"] for s in (0, 1, 2)]
        pairs[f"main-{other}"] = {
            k: paired([x[k] for x in a], [y[k] for y in b]) for k in ("macro10", "masq5", "tpr")
        }
    # Check 2: development-to-test drop of the main method on the 10-class macro AUROC.
    dev = []
    for s in (0, 1, 2):
        m = json.loads((STUDY / f"C1b/main-M-s{s}/metrics.json").read_text(encoding="utf-8"))
        dev.append(m["selected"]["max"]["macro_auc"])
    test = [runs[f"C1b/main-M-s{s}"]["max"]["macro10"] for s in (0, 1, 2)]
    gap = float(np.mean(dev) - np.mean(test))
    check2 = {
        "dev_macro10": stats(dev),
        "test_macro10": stats(test),
        "gap": gap,
        "limit": TEACHER_GAP + 0.01,
        "passed": gap <= TEACHER_GAP + 0.01,
    }
    # Check 3: held-out families, main minus C, paired over seeds 0-2.
    held = {}
    for g, seeds in LOO_SEEDS.items():
        held[g] = {
            fam: {
                "auc": stats([runs[f"C2-loo/{fam}-{g}-M-s{s}"]["held"]["auc"] for s in seeds]),
                "tpr": stats([runs[f"C2-loo/{fam}-{g}-M-s{s}"]["held"]["tpr"] for s in seeds]),
            }
            for fam in FAMILIES
        }
        held[g]["family_mean"] = {
            k: stats(
                [
                    np.mean([runs[f"C2-loo/{f}-{g}-M-s{s}"]["held"][k] for f in FAMILIES])
                    for s in seeds
                ]
            )
            for k in ("auc", "tpr")
        }

    def fam_mean(g, s, k):
        return np.mean([runs[f"C2-loo/{f}-{g}-M-s{s}"]["held"][k] for f in FAMILIES])

    seeds3 = (0, 1, 2)
    diff = paired(
        [fam_mean("main", s, "auc") for s in seeds3], [fam_mean("C", s, "auc") for s in seeds3]
    )
    check3 = {
        "main_minus_C_auc": diff,
        "main_minus_C_tpr": paired(
            [fam_mean("main", s, "tpr") for s in seeds3], [fam_mean("C", s, "tpr") for s in seeds3]
        ),
        "main_minus_S1+score_auc": paired(
            [fam_mean("main", s, "auc") for s in seeds3],
            [fam_mean("S1+score", s, "auc") for s in seeds3],
        ),
        "limit": -0.01,
        "passed": diff["mean"] >= -0.01,
    }
    return {"core": core, "paired": pairs, "held": held, "check2": check2, "check3": check3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    f = ops.add_parser("freeze")
    f.add_argument("--out", type=Path, required=True)
    r = ops.add_parser("run")
    r.add_argument("--lock", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--smoke", action="store_true", help="development windows only (dry run)")
    args = parser.parse_args()
    if args.op == "freeze":
        freeze(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
