"""Inventory disjoint recording holdouts before the experiment is approved."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, experiment, prepare
from canfl.teacher import run, screen

RECORDINGS = (
    "ambient_dyno_drive_benign_anomaly",
    "ambient_dyno_drive_extended_short",
    "ambient_highway_street_driving_long",
    "ambient_dyno_drive_extended_long",
)
FOLD_TEACHER = "scr-data-ep3-s0-followup-recording-holdout-20261129"


def window_plan(context, joint_normal_ids):
    labels = context.table["label"]
    official = np.concatenate((context.dev, context.calibration, context.test))
    dev_held = np.isin(context.recordings[context.dev], RECORDINGS) & (labels[context.dev] == 0)
    calibration_held = np.isin(context.recordings[context.calibration], RECORDINGS)
    result = {}
    for name in RECORDINGS:
        ids = np.flatnonzero(
            (context.recordings == name) & (labels == 0) & (context.table["part"] == "test")
        )
        candidates = np.setdiff1d(ids, official)
        used = np.intersect1d(candidates, joint_normal_ids)
        evaluation = np.setdiff1d(candidates, used)
        calibration = context.calibration[context.recordings[context.calibration] == name]
        if not len(evaluation) or not len(calibration):
            raise ValueError(f"No eligible evaluation or validation calibration for {name}.")
        if np.intersect1d(
            evaluation, np.concatenate((calibration, official, joint_normal_ids))
        ).size:
            raise ValueError(f"Previously evaluated or calibration windows survived in {name}.")
        if np.any(context.table["part"][calibration] != "val"):
            raise ValueError(f"Calibration in {name} is not a validation window.")
        result[name] = {
            "evaluation_count": len(evaluation),
            "evaluation_uids": evaluation.tolist(),
            "recording_calibration_count": len(calibration),
            "recording_calibration_uids": calibration.tolist(),
            "joint_normal_excluded_count": len(used),
            "joint_normal_excluded_uids": used.tolist(),
        }
    attacks = context.dev[labels[context.dev] > 0]
    if len(attacks) != 760 or np.intersect1d(attacks, context.test).size:
        raise ValueError("Holdout attack evaluation must only use the 760 development windows.")
    return {
        "status": "proposed_not_approved",
        "window_table_hash": context.hash,
        "recordings": result,
        "development_excluded_normal_count": int(dev_held.sum()),
        "global_calibration_count": int((~calibration_held).sum()),
        "global_calibration_uids": context.calibration[~calibration_held].tolist(),
        "development_attack_count": len(attacks),
        "development_attack_uids": attacks.tolist(),
    }


def approved_plan(path, digest, context):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Experiment 4 requires the exact approved window plan.")
    approved = json.loads(raw)
    historical = np.concatenate(
        [r["joint_normal_excluded_uids"] for r in approved["recordings"].values()]
    )
    if window_plan(context, np.asarray(historical)) != approved:
        raise ValueError("Approved recording or window membership changed.")
    return approved


def fold_fingerprint():
    root = run.RUNS / FOLD_TEACHER
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    original = json.loads((run.RUNS / data.TEACHER / "config.json").read_text(encoding="utf-8"))
    provenance = {"name", "holdout", "commit", "host", "gpu", "train_windows", "val_windows"}
    if (
        config["holdout"] != ",".join(RECORDINGS)
        or config["commit"] != run.commit()
        or {k: v for k, v in config.items() if k not in provenance}
        != {k: v for k, v in original.items() if k not in provenance}
    ):
        raise ValueError("Fold Teacher does not match the registered ep3 settings.")
    with (root / "best/model.safetensors").open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest()


def fold_pack(context, source):
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    original = data.read_npz(source / "windows.npz", ("window_uid", *data.WINDOW_FIELDS))
    ids = original["window_uid"]
    if (
        context.hash != source_manifest["window_table_hash"]
        or data.uid_digest(ids) != source_manifest["window_uid_sha256"]
    ):
        raise ValueError("Fold pack source changed.")
    labels = context.table["label"]
    excluded = np.isin(context.recordings, RECORDINGS)
    dyno = np.asarray([bool(getattr(s, "dyno", False)) for s in context.segments])[
        context.table["seg"]
    ]
    normal = ids[labels[ids] == 0]
    rng = np.random.default_rng(3)
    filled = []
    available = context.public_normal & ~excluded
    available[ids] = False
    for flag in (False, True):
        need = int(np.sum(excluded[normal] & (dyno[normal] == flag)))
        pool = np.flatnonzero(available & (dyno == flag))
        if need > len(pool):
            condition = "dyno" if flag else "on-road"
            raise ValueError(
                f"{source_manifest['pack']} requires {need} replacement {condition} windows, "
                f"with only {len(pool)} eligible outside the four held recordings."
            )
        filled.append(rng.choice(pool, need, replace=False))
    ids = np.sort(np.concatenate((ids[~excluded[ids]], *filled)))
    context.validate_training(ids, "public")
    if len(ids) != source_manifest["windows"] or excluded[ids].any():
        raise ValueError("Fold replacement count or recording isolation failed.")
    is_attack = labels[ids] > 0
    if int(is_attack.sum()) != source_manifest["attack_windows"]:
        raise ValueError("Fold replacement changed attack counts.")
    return source_manifest, ids, sum(len(v) for v in filled)


def prepare_fold(context, digest, source, shared, out):
    if out.exists() and (out / "pack").exists():
        raise FileExistsError(out / "pack")
    source_manifest, ids, replaced = fold_pack(context, source)
    fold_sha = fold_fingerprint()
    baseline = json.loads((shared / "manifest.json").read_text(encoding="utf-8"))
    if context.hash != baseline["window_table_hash"]:
        raise ValueError("The fold split does not match the initial shared corpus.")
    labels = context.table["label"]
    excluded = np.isin(context.recordings, RECORDINGS)
    is_attack = labels[ids] > 0
    local = np.flatnonzero(
        (context.table["part"] == "local") & context.ambient & (labels == 0) & ~excluded
    )
    context.validate_training(local, "local")
    needed = data.STEPS[-1] * data.BATCH
    if len(local) < needed:
        raise ValueError("The recording holdout left too few local normal windows.")
    local = np.random.default_rng(baseline["local_seed"]).permutation(local)[:needed]
    dev = context.dev[~(excluded[context.dev] & (labels[context.dev] == 0))]
    scorer, _ = prepare.teacher_scorer(context, name=FOLD_TEACHER, weight_sha=fold_sha)
    scores = scorer(ids)
    pack_dir, shared_dir = out / "pack", out / "shared"
    pack_dir.mkdir(parents=True)
    shared_dir.mkdir()
    prepare.save_npz(pack_dir / "windows.npz", **context.raw(ids))
    prepare.save_npz(
        pack_dir / "teacher_scores.npz",
        window_uid=ids,
        score_top5=scores,
        teacher_seen=context.public_normal[ids],
    )
    prepare.save_npz(
        pack_dir / "labels.npz",
        window_uid=ids,
        is_attack=is_attack,
        family=context.families(ids),
        recording_group=context.groups[ids],
    )
    source_manifest.update(
        commit=run.commit(),
        teacher_sha256=fold_sha,
        teacher_name=FOLD_TEACHER,
        window_uid_sha256=data.uid_digest(ids),
        approval_digest=digest,
        replaced_normal_windows=replaced,
    )
    data.write_json(pack_dir / "manifest.json", source_manifest)
    prepare.save_npz(shared_dir / "local.npz", **context.raw(local))
    prepare.save_npz(
        shared_dir / "dev.npz",
        **context.raw(dev),
        label=labels[dev],
        recording_group=context.groups[dev],
    )
    baseline.update(
        commit=run.commit(),
        local_training_size=len(local),
        local_uid_sha256=data.uid_digest(local),
        dev_uid_sha256=data.uid_digest(dev),
        dev_windows=len(dev),
        fold_teacher_sha256=fold_sha,
        approval_digest=digest,
    )
    data.write_json(shared_dir / "manifest.json", baseline)


def evaluation_sets(plan):
    recordings = plan["recordings"]
    eval_ids = {k: np.asarray(v["evaluation_uids"]) for k, v in recordings.items()}
    cal_ids = {k: np.asarray(v["recording_calibration_uids"]) for k, v in recordings.items()}
    global_cal = np.asarray(plan["global_calibration_uids"])
    attacks = np.asarray(plan["development_attack_uids"])
    union = np.concatenate([global_cal, attacks, *eval_ids.values(), *cal_ids.values()])
    if len(np.unique(union)) != len(union):
        raise ValueError("Recording evaluation or calibration sets intersect.")
    return np.sort(union), eval_ids, cal_ids, global_cal, attacks


def score_metrics(ids, scores, eval_ids, cal_ids, global_cal, attacks):
    def take(indices):
        return scores[np.searchsorted(ids, indices)]

    q_global = float(np.quantile(take(global_cal), 0.99))
    attack_scores = take(attacks)
    rows = {}
    for name, normal_ids in eval_ids.items():
        normal = take(normal_ids)
        q_local = float(np.quantile(take(cal_ids[name]), 0.99))
        rows[name] = {
            "windows": len(normal),
            "calibration_windows": len(cal_ids[name]),
            "q99_recording": q_local,
            "global_fp": int(np.sum(normal > q_global)),
            "recording_fp": int(np.sum(normal > q_local)),
            "global_fpr": float(np.mean(normal > q_global)),
            "recording_fpr": float(np.mean(normal > q_local)),
            "pooled_auc": screen._auc(normal, attack_scores),
        }
    normals = np.concatenate([take(v) for v in eval_ids.values()])
    return {
        "q99_global": q_global,
        "global_calibration_windows": len(global_cal),
        "development_attack_windows": len(attacks),
        "pooled_auc": screen._auc(normals, attack_scores),
        "recordings": rows,
    }


def evaluate(context, plan, digest, root, mode):
    ids, *splits = evaluation_sets(plan)
    out = root / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    if mode in ("teacher", "fold"):
        name = data.TEACHER if mode == "teacher" else FOLD_TEACHER
        fingerprint = data.TEACHER_SHA256 if mode == "teacher" else fold_fingerprint()
        scorer, _ = prepare.teacher_scorer(context, name=name, weight_sha=fingerprint)
        models = [(name, scorer(ids))]
    else:
        shared = json.loads((root / "shared/manifest.json").read_text(encoding="utf-8"))
        if (
            shared["approval_digest"] != digest
            or shared["fold_teacher_sha256"] != fold_fingerprint()
        ):
            raise ValueError("Student does not match the approved fold data.")
        device = torch.device("cuda")
        windows = data.encode(context.raw(ids), np.asarray(shared["id_vocab"]))
        models = []
        for group in ("B", "C"):
            for seed in range(3):
                name = f"{group}-s{seed}"
                path = root / "train" / name
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                if config["approval_digest"] != digest or config["commit"] != run.commit():
                    raise ValueError(f"Wrong Student provenance in {name}.")
                model = experiment.make_model(shared, device)
                model.load_state_dict(
                    torch.load(
                        path / f"step-{metrics['selected_step']}.pt",
                        map_location=device,
                        weights_only=True,
                    )
                )
                models.append(
                    (
                        name,
                        experiment.predict(model, windows, device, group, common=False)[
                            "deployment"
                        ],
                    )
                )
    for name, scores in models:
        result = score_metrics(ids, scores, *splits)
        prepare.save_npz(out / f"{name}.npz", window_uid=ids, score=scores)
        data.write_json(
            out / f"{name}.json", result | {"commit": run.commit(), "approval_digest": digest}
        )
        print(f"{name}: held-recording pooled AUROC {result['pooled_auc']:.6f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("plan", "preflight", "prepare", "teacher", "fold", "student")
    )
    parser.add_argument("--joint-normal-uids", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approval-digest")
    parser.add_argument("--source-pack", type=Path)
    parser.add_argument("--shared", type=Path)
    args = parser.parse_args()
    context = data.RoadWindows.load()
    if args.mode != "plan":
        plan = approved_plan(args.plan, args.approval_digest, context)
        if args.mode == "preflight":
            _, indices, n = fold_pack(context, args.source_pack)
            print(f"Fold normal replacement passed: {n} replaced, {len(indices)} windows.")
        elif args.mode == "prepare":
            prepare_fold(context, args.approval_digest, args.source_pack, args.shared, args.out)
        else:
            evaluate(context, plan, args.approval_digest, args.out, args.mode)
        return
    joint = np.asarray(json.loads(args.joint_normal_uids.read_text()), dtype=np.int64)
    if joint.shape != (768,) or len(np.unique(joint)) != 768:
        raise ValueError("Expected the 768 historical joint-holdout normal UIDs.")
    plan = window_plan(context, joint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.write_json(args.out, plan)
    for name, row in plan["recordings"].items():
        print(
            f"{name}: {row['evaluation_count']} eval, {row['recording_calibration_count']} cal, "
            f"{row['joint_normal_excluded_count']} additional historical exclusions."
        )


if __name__ == "__main__":
    main()
