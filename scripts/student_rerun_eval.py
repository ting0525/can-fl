"""2.3-17: score every Student once on calibration, development and test windows (pre-registered).

Same two operations as 2.3-14 (``scripts/student_fm_test.py``), extended to all models:

- ``freeze``: after all training and before any test score, write ``lock.json`` with the SHA-256
  of every selected checkpoint (2.3-12 C1b, C1c, C2-loo, C3-ctrl and the 144 new 2.3-17 runs),
  its config and metrics, the calibration file, the Teacher reference, the ROAD metadata and this
  script. It re-derives each selected step from the stored development history and refuses on
  any mismatch or missing run. No model is loaded and no test window is scored.
- ``run``: verify every hash, then score once. For each model it saves the raw filling and
  score-head outputs (calibration halves A and B, development, test, and for models that saw
  every family the 13 whole masquerade recordings) and the metrics under both fusions:
  ``q_align`` (final, 2.3-15) and ``percentile`` (2.3-11..14). Threshold = q99 of the fused
  calibration half B. Paired comparisons and the registered rules are applied afterwards from
  ``result.json`` (no model needed).

    PYTHONPATH=src:scripts python scripts/student_rerun_eval.py freeze --out <dir>/lock.json
    PYTHONPATH=src:scripts python scripts/student_rerun_eval.py run --lock <dir>/lock.json \\
        --out <dir>/result [--smoke]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import student_fm_test as sft
import torch

from canfl.student import data, fm_train
from canfl.student.model import Windows

STUDY = sft.STUDY
RR = STUDY.parent / "student-rerun-20261219"
OLD_STAGES = ("C1b", "C1c", "C2-loo", "C3-ctrl")
NEW_STAGES = ("seen", "loo", "loo-ref")
NEW_COUNT = 144
SCALES = ("q_align", "percentile")


def planned_runs(partial=False):
    runs = []
    for stage in OLD_STAGES:
        runs += [STUDY / stage / p.name for p in sorted((STUDY / stage).iterdir()) if p.is_dir()]
    new = [
        RR / s / p.name
        for s in NEW_STAGES
        if (RR / s).is_dir()
        for p in sorted((RR / s).iterdir())
        if p.is_dir()
    ]
    if len(new) != NEW_COUNT and not partial:
        raise SystemExit(f"expected {NEW_COUNT} new runs, found {len(new)}")
    return runs + new


def rel(path):
    return str(path.relative_to(STUDY.parent))


def freeze(args):
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a lock is written once")
    context = data.RoadWindows.load()
    d25 = json.loads(sft.D25_MANIFEST.read_text(encoding="utf-8"))
    if data.uid_digest(context.test) != d25["test_uid_sha256"]:
        raise SystemExit("Test window order differs from the registered manifest")
    if data.uid_digest(context.dev) != d25["dev_uid_sha256"]:
        raise SystemExit("Development windows differ from the registered manifest")
    if context.hash != d25["window_table_hash"]:
        raise SystemExit("ROAD v2 window table changed")
    locked = []
    for path in planned_runs(args.partial):
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if config["smoke"] or len(config["commit"]) != 40:
            raise SystemExit(f"{rel(path)}: smoke run or no committed source version")
        dev = metrics["development"]
        step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
        if step != metrics["selected_step"]:
            raise SystemExit(f"{rel(path)}: selected step does not follow the registered rule")
        locked.append(
            {
                "run": rel(path),
                "group": config["group"],
                "size": config["size"],
                "seed": config["seed"],
                "held_family": config["held_family"],
                "gpu": config.get("gpu"),
                "step": step,
                "train_commit": config["commit"],
                "pack": config.get("pack"),
                "config_sha256": sft.sha(path / "config.json"),
                "metrics_sha256": sft.sha(path / "metrics.json"),
                "checkpoint_sha256": sft.sha(path / f"step-{step}.pt"),
            }
        )
    masq = sft.masquerade_recordings(context)
    lock = {
        "step": "2.3-17",
        "partial": args.partial,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script_sha256": sft.sha(__file__),
        "helper_sha256": sft.sha(sft.__file__),
        "window_table_hash": context.hash,
        "test_uid_sha256": d25["test_uid_sha256"],
        "dev_uid_sha256": d25["dev_uid_sha256"],
        "calibration_sha256": sft.sha(sft.CAL),
        "calibration_uid_sha256": d25["calibration_uid_sha256"],
        "vocab_manifest_sha256": sft.sha(sft.VOCAB_MANIFEST),
        "teacher_reference_sha256": sft.sha(sft.TEACHER_REF),
        "teacher_reference_json_sha256": sft.sha(sft.TEACHER_REF_JSON),
        "metadata_sha256": sft.sha(sft.META),
        "masquerade_recordings": {k: v["part"] for k, v in sorted(masq.items())},
        "runs": locked,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    print(f"locked {len(locked)} checkpoints")


def verify(lock):
    if sft.sha(__file__) != lock["script_sha256"] or sft.sha(sft.__file__) != lock["helper_sha256"]:
        raise SystemExit("The evaluation scripts changed after locking")
    for path, key in (
        (sft.CAL, "calibration_sha256"),
        (sft.VOCAB_MANIFEST, "vocab_manifest_sha256"),
        (sft.TEACHER_REF, "teacher_reference_sha256"),
        (sft.TEACHER_REF_JSON, "teacher_reference_json_sha256"),
        (sft.META, "metadata_sha256"),
    ):
        if sft.sha(path) != lock[key]:
            raise SystemExit(f"{path} changed after locking")
    for r in lock["runs"]:
        path = STUDY.parent / r["run"]
        for f, key in (
            ("config.json", "config_sha256"),
            ("metrics.json", "metrics_sha256"),
            (f"step-{r['step']}.pt", "checkpoint_sha256"),
        ):
            if sft.sha(path / f) != r[key]:
                raise SystemExit(f"{r['run']}/{f} changed after locking")


def load(path, step, vocab, device):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    width, layers = fm_train.SIZES[config["size"]]
    if config["group"] == "LSTM":
        model = fm_train.NextFrameLSTM(len(vocab))
    else:
        model = fm_train.FMStudent(
            len(vocab),
            width=width,
            layers=layers,
            feat=config["feat"],
            dense=config.get("dense", False),
        )
    model.load_state_dict(torch.load(path / f"step-{step}.pt", weights_only=True))
    score_on, _, label_on, is_lstm = fm_train.GROUPS[config["group"]]
    head = (score_on or label_on) and not is_lstm
    return model.to(device), head, config.get("local_fill", True)


def metrics_for(scale, ca, cb, sets, labels, bench, held):
    fused = {k: fm_train.fuse(ca, v, "max", scale) for k, v in sets.items()}
    q = float(np.quantile(fm_train.fuse(ca, cb, "max", scale), 0.99))
    out = {"q99": q}
    for part in ("dev", "test"):
        normal = labels[part] == 0
        row = sft.class_metrics(fused[part], labels[part], normal, q, bench[part])
        if held:
            row["held"] = sft.family_result(row["per_class"], held)
        out[part] = row
    return out, fused


def run(args):
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if lock["partial"] and not args.smoke:
        raise SystemExit("A partial lock is for smoke runs only")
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
    vocab = np.asarray(json.loads(sft.VOCAB_MANIFEST.read_text(encoding="utf-8"))["id_vocab"])
    cal, cal_raw = fm_train.load_windows(sft.CAL, vocab, ("label", "recording_group"))
    if not np.all(cal_raw["label"] == 0):
        raise SystemExit("Calibration windows must be normal")
    ha, hb = fm_train.calibration_halves(len(cal.ids))
    cal_a = Windows(*(x[ha] for x in cal))
    cal_b = Windows(*(x[hb] for x in cal))
    # --smoke: the "test" slot holds the development windows again (no test window is read)
    parts = {"dev": context.dev, "test": context.dev if args.smoke else context.test}
    dyno_seg = np.array([getattr(s, "dyno", False) is True for s in context.segments])
    labels, bench, encoded, recs_of = {}, {}, {}, {}
    for part, ids in parts.items():
        labels[part] = context.table["label"][ids]
        bench[part] = (labels[part] == 0) & dyno_seg[context.table["seg"][ids]]
        encoded[part] = data.encode(context.raw(ids), vocab)
        recs_of[part] = context.recordings[ids]
    recs = sft.whole_recordings(context, vocab, skip_part="test" if args.smoke else None)
    args.out.mkdir(parents=True)
    (args.out / "scores").mkdir()
    np.savez_compressed(
        args.out / "windows.npz",
        **{f"{p}_uid": parts[p] for p in parts},
        **{f"{p}_label": labels[p] for p in parts},
        **{f"{p}_recording": recs_of[p].astype(str) for p in parts},
        **{f"{p}_bench": bench[p] for p in parts},
        cal_a_recording=np.asarray(cal_raw["recording_group"])[ha].astype(str),
        cal_b_recording=np.asarray(cal_raw["recording_group"])[hb].astype(str),
    )
    out = {"lock_sha256": sft.sha(args.lock), "smoke": args.smoke, "runs": {}}
    runs = lock["runs"][: args.limit] if args.limit else lock["runs"]
    print(f"ready {time.time() - t0:.0f}s; {len(runs)} runs", flush=True)
    for r in runs:
        path = STUDY.parent / r["run"]
        model, head, fill = load(path, r["step"], vocab, device)

        def score(windows, model=model, head=head, fill=fill):
            return fm_train.score_windows(model, windows, device, head, fill=fill)

        ca, cb = score(cal_a), score(cal_b)
        sets = {p: score(encoded[p]) for p in parts}
        saved = {f"{k}|{c}": v[c] for k, v in (("cal_a", ca), ("cal_b", cb)) for c in v}
        saved |= {f"{p}|{c}": sets[p][c] for p in sets for c in sets[p]}
        res = {k: r[k] for k in ("group", "size", "seed", "held_family", "gpu", "step")}
        for scale in SCALES:
            res[scale], _ = metrics_for(scale, ca, cb, sets, labels, bench, r["held_family"])
        if not r["held_family"]:
            mor = {s: {} for s in SCALES}
            for name, rec in recs.items():
                raw = score(rec["win"])
                saved |= {f"rec|{name}|{c}": raw[c] for c in raw}
                for scale in SCALES:
                    x = sft.per_message(
                        len(rec["t"]), rec["starts"], fm_train.fuse(ca, raw, "max", scale)
                    )
                    aucs = sft.moriano_aucs(rec["t"], x, rec["a"], rec["b"], "max")
                    mor[scale][name] = {
                        "part": rec["part"],
                        "kind": rec["kind"],
                        "mean": float(np.nanmean(aucs)),
                    }
            for scale in SCALES:
                res[scale]["moriano"] = mor[scale]
        out["runs"][r["run"]] = res
        np.savez_compressed(args.out / "scores" / f"{r['run'].replace('/', '__')}.npz", **saved)
        q = res["q_align"]
        print(
            f"{r['run']}: dev10={q['dev']['macro10']:.4f} test10={q['test']['macro10']:.4f} "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    if not args.smoke:
        with np.load(sft.TEACHER_REF) as tr:
            if tr["teacher_sha256"].item() != data.TEACHER_SHA256:
                raise SystemExit("Teacher reference does not match the distilled Teacher")
            np.testing.assert_array_equal(tr["window_uid"], parts["test"])
            teacher = tr["score_top5"]
        tq = json.loads(sft.TEACHER_REF_JSON.read_text(encoding="utf-8"))["q99"]
        out["teacher_test"] = sft.class_metrics(
            teacher, labels["test"], labels["test"] == 0, tq, bench["test"]
        )
        np.savez_compressed(args.out / "teacher-test.npz", score=teacher, q99=tq)
    out["seconds"] = time.time() - t0
    (args.out / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"done {out['seconds']:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    f = ops.add_parser("freeze")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--partial", action="store_true", help="smoke only: lock what exists now")
    r = ops.add_parser("run")
    r.add_argument("--lock", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--smoke", action="store_true", help="development windows only (dry run)")
    r.add_argument("--limit", type=int, default=0, help="smoke only: first N locked runs")
    args = parser.parse_args()
    if args.op == "freeze":
        freeze(args)
    else:
        if args.limit and not args.smoke:
            raise SystemExit("--limit is for smoke runs only")
        run(args)


if __name__ == "__main__":
    main()
