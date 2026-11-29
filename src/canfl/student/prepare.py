"""Build audited ROAD v2 input bundles from the fixed Teacher checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from canfl.student import data
from canfl.teacher import mlm, run, screen


def save_npz(path, **values):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def summarize_sources(recordings):
    names, counts = np.unique(recordings, return_counts=True)
    return dict(zip(names.tolist(), counts.tolist(), strict=True))


def prepare_shared(context, out, commit):
    if out.exists():
        raise FileExistsError(out)
    local = np.flatnonzero(
        (context.table["part"] == "local") & context.ambient & (context.table["label"] == 0)
    )
    context.validate_training(local, "local")
    needed = data.STEPS[-1] * data.BATCH
    if len(local) < needed:
        raise ValueError("Too few local windows for the pre-registered training schedule.")
    training = np.random.default_rng(31).permutation(local)[:needed]
    vocab = context.vocab()
    if not len(vocab):
        raise ValueError("The public normal ID vocabulary is empty.")
    out.mkdir(parents=True)
    data.write_json(
        out / "manifest.json",
        {
            "commit": commit,
            "window_table_hash": context.hash,
            "split": "v2",
            "window": data.WINDOW,
            "id_vocab": vocab.tolist(),
            "local_seed": 31,
            "local_pool_size": len(local),
            "local_training_size": len(training),
            "local_uid_sha256": data.uid_digest(training),
            "dev_uid_sha256": data.uid_digest(context.dev),
            "calibration_uid_sha256": data.uid_digest(context.calibration),
            "test_uid_sha256": data.uid_digest(context.test),
            "local_recordings": summarize_sources(context.recordings[training]),
            "dev_windows": len(context.dev),
            "calibration_windows": len(context.calibration),
            "test_windows": len(context.test),
        },
    )
    save_npz(out / "local.npz", **context.raw(training))
    for name, indices in (("dev", context.dev), ("calibration", context.calibration)):
        save_npz(
            out / f"{name}.npz",
            **context.raw(indices),
            label=context.table["label"][indices],
            recording_group=context.groups[indices],
        )
    print(
        f"Shared data: {len(vocab)} known IDs + UNK, {len(training)}/{len(local)} local windows, "
        f"{len(context.dev)} development windows, {len(context.calibration)} calibration windows.",
        flush=True,
    )


def teacher_scorer(
    context, *, per_message=False, name=data.TEACHER, weight_sha=data.TEACHER_SHA256
):
    root = run.RUNS / name
    cfg = json.loads((root / "config.json").read_text())
    with (root / "best" / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != weight_sha:
        raise ValueError("Frozen Teacher weights do not match their registered fingerprint.")
    torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
    teacher = mlm.Teacher(cfg["kind"], path=str(root / "best"))

    def score(ids):
        values = []
        for first in range(0, len(ids), 128):
            part = ids[first : first + 128]
            texts = run.texts(
                context.segments, context.table, part, data.WINDOW, cfg["decimals"], cfg["fields"]
            )
            seqs = mlm.encode(teacher.tok, texts, cfg["kind"], cfg["segments"])
            nll, _ = mlm.score_grouped_stats(
                teacher, seqs, len(part), data.WINDOW, seqs_per_batch=8
            )
            if not np.isfinite(nll).all():
                raise ValueError("Teacher did not score every frame.")
            nll = nll.astype(np.float32)
            values.append(nll if per_message else screen.window_scores(nll, k=5).astype(np.float32))
            print(f"Teacher scored {min(first + 128, len(ids))}/{len(ids)} requested windows.")
        return np.concatenate(values)

    return score, cfg


def prepare_pack(context, args, commit):
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    if (
        shared["window_table_hash"] != context.hash
        or shared["id_vocab"] != context.vocab().tolist()
    ):
        raise ValueError("Shared data and ROAD window table or ID vocabulary differ.")
    with (
        np.load(args.pilot / "alignment.npz") as alignment,
        np.load(args.pilot / "pack.npz") as original,
    ):
        mixed = alignment["window_idx"]
        original_scores = original["score_top5"]
        original_raw = {key: original[key] for key in data.WINDOW_FIELDS[:-1]}
    archive = json.loads((args.pilot / "pack-audit.json").read_text())
    if (
        archive["teacher"] != data.TEACHER
        or archive["teacher_weights_sha256"] != data.TEACHER_SHA256
    ):
        raise ValueError("Existing pack provenance does not match the frozen Teacher.")
    regenerated = context.raw(mixed)
    for key, value in original_raw.items():
        np.testing.assert_array_equal(regenerated[key], value)
    ids = context.pack_indices(mixed, args.kind, args.family)
    context.validate_training(ids, "public")
    raw = context.raw(ids)
    scores = np.empty(len(ids), dtype=np.float32)
    lookup = dict(zip(mixed.tolist(), original_scores.tolist(), strict=True))
    inherited = np.isin(ids, mixed)
    scores[inherited] = [lookup[i] for i in ids[inherited]]
    score, cfg = teacher_scorer(context)
    if not inherited.all():
        scores[~inherited] = score(ids[~inherited])
    audited = np.random.default_rng(607).choice(len(ids), 8, replace=False)
    rebuilt = context.raw(ids[audited])
    for key in data.WINDOW_FIELDS:
        np.testing.assert_array_equal(rebuilt[key], raw[key][audited])
    max_error = float(np.max(np.abs(scores[audited] - score(ids[audited]))))
    if max_error > 0.0005 or not np.isfinite(scores).all():
        raise ValueError(f"Pack accuracy gate failed, maximum absolute error {max_error}.")
    labels = context.table["label"][ids] > 0
    seen = context.public_normal[ids]
    manifest = {
        "commit": commit,
        "window_table_hash": context.hash,
        "kind": args.kind,
        "held_family": args.family,
        "split": "v2",
        "teacher": data.TEACHER,
        "teacher_sha256": data.TEACHER_SHA256,
        "teacher_score_settings": {
            key: cfg[key] for key in ("window", "segments", "fields", "decimals", "kind")
        },
        "id_vocab_size": len(shared["id_vocab"]),
        "windows": len(ids),
        "window_uids": ids.tolist(),
        "window_uid_sha256": data.uid_digest(ids),
        "normal_windows": int((~labels).sum()),
        "attack_windows": int(labels.sum()),
        "teacher_seen": int(seen.sum()),
        "recordings": summarize_sources(context.recordings[ids]),
        "attack_families": summarize_sources(context.families(ids[labels])),
        "inherited_scores": int(inherited.sum()),
        "audit_window_uids": ids[audited].tolist(),
        "audit_max_top5_error": max_error,
        "seen_bias_reference": {
            "train_normal_median": 3.4891,
            "dev_normal_median": 3.7631,
            "auc": 0.6160,
        },
    }
    args.out.mkdir(parents=True)
    save_npz(args.out / "windows.npz", **raw)
    save_npz(args.out / "teacher_scores.npz", window_uid=ids, score_top5=scores, teacher_seen=seen)
    save_npz(
        args.out / "labels.npz",
        window_uid=ids,
        is_attack=labels,
        family=context.families(ids),
        recording_group=context.groups[ids],
    )
    data.write_json(args.out / "manifest.json", manifest)
    print(
        f"{args.kind}/{args.family or 'all'} pack: {len(ids)} windows, "
        f"{manifest['normal_windows']} normal, {manifest['attack_windows']} attack; "
        f"audit max error={max_error:.8f}.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    common = sub.add_parser("shared")
    common.add_argument("--out", type=Path, required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("--kind", choices=("mixed", "normal"), required=True)
    pack.add_argument("--family", choices=data.FAMILIES)
    pack.add_argument("--pilot", type=Path, required=True)
    pack.add_argument("--shared", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    commit = run.commit()
    context = data.RoadWindows.load()
    if args.operation == "shared":
        prepare_shared(context, args.out, commit)
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        prepare_pack(context, args, commit)


if __name__ == "__main__":
    main()
