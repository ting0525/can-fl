"""2.3-11 C2: recording-holdout data for FM-guided Students and their cross-recording evaluation.

The four held-out recordings and the approved window plan come from experiment 4 (2.3-10).
``shared`` removes those recordings from the expanded local pool (order kept) and from the
calibration set (global q99). ``evaluate`` scores trained runs on the plan's unused normal
windows, each recording's own calibration windows and the development attacks.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, fm_train
from canfl.student.model import Windows
from canfl.student.prepare import save_npz
from canfl.teacher import screen

HOLDOUT = (
    "ambient_dyno_drive_benign_anomaly",
    "ambient_dyno_drive_extended_short",
    "ambient_highway_street_driving_long",
    "ambient_dyno_drive_extended_long",
)
GLOBAL_CALIBRATION = 4233


def make_shared(args):
    context = data.RoadWindows.load()
    manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    local = data.read_npz(args.source / "local.npz", ("window_uid", *data.WINDOW_FIELDS))
    keep = ~np.isin(context.recordings[local["window_uid"]], HOLDOUT)
    fields = ("window_uid", *data.WINDOW_FIELDS, "label", "recording_group")
    cal = data.read_npz(args.calibration, fields)
    cal_keep = ~np.isin(context.recordings[cal["window_uid"]], HOLDOUT)
    if int(cal_keep.sum()) != GLOBAL_CALIBRATION:
        raise ValueError("Held-out calibration size differs from the approved plan.")
    args.out.mkdir(parents=True)
    save_npz(args.out / "local.npz", **{k: v[keep] for k, v in local.items()})
    save_npz(args.out / "calibration.npz", **{k: v[cal_keep] for k, v in cal.items()})
    os.symlink((args.source / "dev.npz").resolve(), args.out / "dev.npz")
    manifest.update(
        holdout_recordings=list(HOLDOUT),
        local_pool_size=int(keep.sum()),
        local_training_size=int(keep.sum()),
        local_uid_sha256=data.uid_digest(local["window_uid"][keep]),
        calibration_uid_sha256=data.uid_digest(cal["window_uid"][cal_keep]),
        calibration_windows=int(cal_keep.sum()),
    )
    data.write_json(args.out / "manifest.json", manifest)
    print(f"Holdout shared: {int(keep.sum())} local, {int(cal_keep.sum())} calibration windows.")


def load_model(run_dir, vocab, device):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    width, layers = fm_train.SIZES[config["size"]]
    if config["group"] == "LSTM":
        model = fm_train.NextFrameLSTM(len(vocab))
    else:
        model = fm_train.FMStudent(len(vocab), width=width, layers=layers, feat=config["feat"])
    step = metrics["selected_step"]
    model.load_state_dict(torch.load(run_dir / f"step-{step}.pt", weights_only=True))
    score_on, _, label_on, is_lstm = fm_train.GROUPS[config["group"]]
    return model.to(device), config, (score_on or label_on) and not is_lstm


def rates(normal, threshold):
    return float(np.mean(normal > threshold))


def evaluate(args):
    context = data.RoadWindows.load()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    fields = ("window_uid", *data.WINDOW_FIELDS, "label", "recording_group")
    cal = data.read_npz(args.shared / "calibration.npz", fields)
    half_a, half_b = fm_train.calibration_halves(len(cal["window_uid"]))
    cal_windows = data.encode(cal, vocab)
    groups = {
        "eval": {r: np.asarray(v["evaluation_uids"]) for r, v in plan["recordings"].items()},
        "own": {
            r: np.asarray(v["recording_calibration_uids"]) for r, v in plan["recordings"].items()
        },
    }
    attacks = np.asarray(plan["development_attack_uids"])
    labels = context.table["label"][attacks]
    device = torch.device(args.device)
    encoded = {}

    def windows(uids):
        key = data.uid_digest(uids)
        if key not in encoded:
            encoded[key] = data.encode(context.raw(uids), vocab)
        return encoded[key]

    args.out.mkdir(parents=True, exist_ok=True)
    for run_dir in args.runs:
        model, config, head = load_model(run_dir, vocab, device)
        a = fm_train.score_windows(model, Windows(*(t[half_a] for t in cal_windows)), device, head)
        b = fm_train.score_windows(model, Windows(*(t[half_b] for t in cal_windows)), device, head)
        global_q = float(np.quantile(fm_train.fuse(a, b), 0.99))
        att = fm_train.fuse(a, fm_train.score_windows(model, windows(attacks), device, head))
        rows = {}
        for rec in HOLDOUT:
            normal = fm_train.fuse(
                a, fm_train.score_windows(model, windows(groups["eval"][rec]), device, head)
            )
            own = fm_train.fuse(
                a, fm_train.score_windows(model, windows(groups["own"][rec]), device, head)
            )
            own_q = float(np.quantile(own, 0.99))
            per_class = {
                k: screen._auc(normal, att[labels == k]) for k in np.unique(labels) if k > 0
            }
            rows[rec] = {
                "normal_windows": len(normal),
                "own_calibration_windows": len(own),
                "fpr_global_q99": rates(normal, global_q),
                "fpr_own_q99": rates(normal, own_q),
                "auc_vs_development_attacks_optimistic": float(np.mean(list(per_class.values()))),
            }
        summary = {
            "run": str(run_dir),
            "config": config,
            "global_q99": global_q,
            "recordings": rows,
            "equal_weight": {
                key: float(np.mean([row[key] for row in rows.values()]))
                for key in (
                    "fpr_global_q99",
                    "fpr_own_q99",
                    "auc_vs_development_attacks_optimistic",
                )
            },
        }
        data.write_json(args.out / f"{run_dir.name}.json", summary)
        print(run_dir.name, summary["equal_weight"], flush=True)
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    s = sub.add_parser("shared")
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--calibration", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--plan", type=Path, required=True)
    e.add_argument("--shared", type=Path, required=True)
    e.add_argument("--runs", type=Path, nargs="+", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--device", default="cuda")
    args = parser.parse_args()
    make_shared(args) if args.operation == "shared" else evaluate(args)


if __name__ == "__main__":
    main()
