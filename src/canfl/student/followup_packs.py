"""Plan, score, and materialize the registered follow-up knowledge packs."""

import argparse
import json
from pathlib import Path

import numpy as np

from canfl.student import data, prepare
from canfl.teacher import run, screen

PACKS = ("P0", "P1", "P2")
PACK_SEED = 3


def plan_indices(context, base):
    rng = np.random.default_rng(PACK_SEED)
    mixed = base["all"]
    labels = context.table["label"]
    normal = mixed[labels[mixed] == 0]
    classes = np.unique(labels[mixed][labels[mixed] > 0])
    if len(normal) != 768 or len(classes) != 10:
        raise ValueError("Original pack counts or classes changed.")
    dyno = np.asarray([bool(getattr(s, "dyno", False)) for s in context.segments])
    dyno = dyno[context.table["seg"]]
    eligible_normal = context.public_normal.copy()
    eligible_normal[normal] = False
    n_dyno = round(6912 * float(np.mean(dyno[normal])))
    added = [
        rng.choice(np.flatnonzero(eligible_normal & (dyno == flag)), count, replace=False)
        for flag, count in ((True, n_dyno), (False, 6912 - n_dyno))
    ]
    normal_large = np.concatenate((normal, *added))
    public = context.table["part"] == "public"
    capped = []
    for cls in classes:
        candidates = np.flatnonzero(public & (labels == cls))
        capped.append(
            rng.choice(candidates, 480, replace=False) if len(candidates) > 480 else candidates
        )
    attacks = np.concatenate(capped)
    families = context.families(attacks)

    result = {}
    for name, old in base.items():
        context.validate_training(old, "public")
        old_attacks = old[labels[old] > 0]
        if len(old) != 1248 or len(old_attacks) != 480:
            raise ValueError(f"Original pack all/holdout size changed in {name}.")
        np.testing.assert_array_equal(np.sort(old[labels[old] == 0]), np.sort(normal))
        p2_attacks = attacks[families != name] if name != "all" else attacks
        for pack, ids in (
            ("P0", old),
            ("P1", np.sort(np.concatenate((normal_large, old_attacks)))),
            ("P2", np.sort(np.concatenate((normal_large, p2_attacks)))),
        ):
            context.validate_training(ids, "public")
            if name != "all" and name in context.families(ids):
                raise ValueError(f"Held family {name} survived in {pack}.")
            if name != "all":
                old_held = mixed[context.families(mixed) == name]
                if np.isin(context.groups[ids], context.groups[old_held]).any():
                    raise ValueError(f"A related held-family recording survived in {pack}/{name}.")
            result[f"{pack}/{name}"] = ids
    return result


def split_indices(plan):
    return np.unique(np.concatenate([np.asarray(ids) for ids in plan.values()]))


def read_plan(path, context):
    document = json.loads(path.read_text(encoding="utf-8"))
    if document["window_table_hash"] != context.hash or document["teacher"] != data.TEACHER_SHA256:
        raise ValueError("Pack plan does not match the registered window table or Teacher.")
    return {k: np.asarray(v, dtype=np.int64) for k, v in document["packs"].items()}


def score_shard(context, plan, out, index, shards):
    all_ids = split_indices(plan)
    ids = np.array_split(all_ids, shards)[index]
    if not len(ids):
        raise ValueError("Empty Teacher scoring shard.")
    out.parent.mkdir(parents=True, exist_ok=True)
    scorer, _ = prepare.teacher_scorer(context, per_message=True)
    values = scorer(ids)
    if values.shape != (len(ids), data.WINDOW) or not np.isfinite(values).all():
        raise ValueError("Missing per-message NLL.")
    prepare.save_npz(out, window_uid=ids, msg_nll=values)


def materialize(context, plan, previous, shards, out):
    ids, nll = [], []
    for shard in shards:
        raw = data.read_npz(shard, ("window_uid", "msg_nll"))
        ids.append(raw["window_uid"])
        nll.append(raw["msg_nll"])
    ids, nll = np.concatenate(ids), np.concatenate(nll)
    np.testing.assert_array_equal(ids, split_indices(plan))
    if nll.shape != (len(ids), data.WINDOW) or not np.isfinite(nll).all():
        raise ValueError("Incomplete Teacher NLL matrix.")
    top5 = screen.window_scores(nll, k=5).astype(np.float32)
    original = data.read_npz(
        previous / "mixed/teacher_scores.npz", ("window_uid", "score_top5", "teacher_seen")
    )
    np.testing.assert_array_equal(original["window_uid"], plan["P0/all"])
    error = float(
        np.max(np.abs(top5[np.searchsorted(ids, original["window_uid"])] - original["score_top5"]))
    )
    if error > 0.0005:
        raise ValueError(f"Original Top-5 audit exceeded tolerance: {error:.8f}.")
    for key, indices in plan.items():
        pack, family = key.split("/")
        context.validate_training(indices, "public")
        i = np.searchsorted(ids, indices)
        target = out / pack / family
        target.mkdir(parents=True)
        labels = context.table["label"][indices] > 0
        prepare.save_npz(target / "windows.npz", **context.raw(indices))
        prepare.save_npz(
            target / "teacher_scores.npz",
            window_uid=indices,
            score_top5=top5[i],
            teacher_seen=context.public_normal[indices],
        )
        prepare.save_npz(target / "message_scores.npz", window_uid=indices, msg_nll=nll[i])
        prepare.save_npz(
            target / "labels.npz",
            window_uid=indices,
            is_attack=labels,
            family=context.families(indices),
            recording_group=context.groups[indices],
        )
        data.write_json(
            target / "manifest.json",
            {
                "commit": run.commit(),
                "kind": "mixed",
                "pack": pack,
                "held_family": None if family == "all" else family,
                "window_table_hash": context.hash,
                "window_uid_sha256": data.uid_digest(indices),
                "windows": len(indices),
                "normal_windows": int((~labels).sum()),
                "attack_windows": int(labels.sum()),
                "attack_classes": prepare.summarize_sources(
                    context.table["label"][indices][labels]
                ),
                "teacher_sha256": data.TEACHER_SHA256,
                "top5_original_max_abs_error": error,
            },
        )
        print(f"{key} {len(indices)} windows; original Top-5 max error {error:.8f}.")


def dense_normal(context, source, out):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    messages = data.read_npz(source / "message_scores.npz", ("window_uid", "msg_nll"))
    ids = messages["window_uid"]
    if manifest["window_uid_sha256"] != data.uid_digest(ids):
        raise ValueError("Dense normal source UID mismatch.")
    normal = context.public_normal[ids]
    ids = ids[normal]
    context.validate_training(ids, "public")
    if len(ids) != manifest["normal_windows"]:
        raise ValueError("Dense normal source counts differ from the registered pack.")
    out.mkdir(parents=True)
    prepare.save_npz(out / "windows.npz", **context.raw(ids))
    prepare.save_npz(
        out / "message_scores.npz", window_uid=ids, msg_nll=messages["msg_nll"][normal]
    )
    manifest.update(
        kind="normal",
        windows=len(ids),
        attack_windows=0,
        attack_classes={},
        window_uid_sha256=data.uid_digest(ids),
    )
    data.write_json(out / "manifest.json", manifest)
    print(f"E-dense normal-only pack: {len(ids)} windows.")


def expanded_local(context, shared, out):
    manifest = json.loads((shared / "manifest.json").read_text(encoding="utf-8"))
    local = np.flatnonzero(
        (context.table["part"] == "local") & context.ambient & (context.table["label"] == 0)
    )
    context.validate_training(local, "local")
    order = np.random.default_rng(manifest["local_seed"]).permutation(local)
    head = order[: manifest["local_training_size"]]
    if (
        len(order) != 112613
        or data.uid_digest(head) != manifest["local_uid_sha256"]
        or data.uid_digest(context.dev) != manifest["dev_uid_sha256"]
    ):
        raise ValueError("Expanded local or development data changed.")
    dyno = np.asarray([bool(getattr(segment, "dyno", False)) for segment in context.segments])
    manifest.update(
        commit=run.commit(),
        local_training_size=len(order),
        local_uid_sha256=data.uid_digest(order),
        development_dyno=dyno[context.table["seg"][context.dev]].tolist(),
    )
    out.mkdir(parents=True)
    prepare.save_npz(out / "local.npz", **context.raw(order))
    (out / "dev.npz").symlink_to((shared / "dev.npz").resolve())
    data.write_json(out / "manifest.json", manifest)
    print(f"Expanded local pool: {len(order)} normal windows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=("plan", "score", "materialize", "dense-normal", "expanded-local")
    )
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--scores", type=Path, nargs="+")
    args = parser.parse_args()
    context = data.RoadWindows.load()
    if args.operation == "dense-normal":
        dense_normal(context, args.previous, args.out)
    elif args.operation == "expanded-local":
        expanded_local(context, args.previous, args.out)
    elif args.operation == "plan":
        paths = {"all": "mixed", **dict(zip(data.FAMILIES, data.FAMILIES, strict=True))}
        base = {
            key: data.read_npz(
                args.previous / value / "windows.npz", ("window_uid", *data.WINDOW_FIELDS)
            )["window_uid"]
            for key, value in paths.items()
        }
        plan = plan_indices(context, base)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        data.write_json(
            args.plan,
            {
                "commit": run.commit(),
                "window_table_hash": context.hash,
                "teacher": data.TEACHER_SHA256,
                "seed": PACK_SEED,
                "packs": {key: ids.tolist() for key, ids in plan.items()},
            },
        )
        print(f"{len(plan)} pack plans, {len(split_indices(plan))} unique scoring windows.")
    else:
        plan = read_plan(args.plan, context)
        if args.operation == "score":
            if not 0 <= args.index < args.shards:
                parser.error("--index must be in [0, --shards).")
            score_shard(context, plan, args.out, args.index, args.shards)
        else:
            materialize(context, plan, args.previous, args.scores, args.out)


if __name__ == "__main__":
    main()
