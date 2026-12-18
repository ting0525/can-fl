"""2.3-11 K stage: label-free FM knowledge packs (scores and compressed per-message features).

The frozen FM (ModernBERT Teacher) runs once. One fixed random permutation of every public
window is filtered (held-out family or held-out recordings) and its first PACK_SIZE windows
form a pack, so packs differ only by the removed windows and their replacements. Labels are
read only for audits, the C reference group and evaluation statistics.

2.3-17: ``--size`` takes the first N windows of the same order (so a smaller pack is a subset of
a larger one), ``--from-cache`` builds packs from an earlier build's FM caches without loading
the FM (every window must be in that cache), packs also carry the per-message FM NLL
(``fm_msg_nll.npz``, for main-dense), and ``add-msg-nll`` adds that file to an existing pack.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from canfl.student import data
from canfl.student.prepare import save_npz
from canfl.teacher import mlm, run, screen

PACK_SIZE = 8192
PACK_SEED = 2311
AUDIT_SEED = 607
MSG_DIMS, WIN_DIMS = 32, 64
HIDDEN = 768


def public_order(context):
    """Every public window in one fixed random order (no labels involved)."""
    pool = np.flatnonzero(context.table["part"] == "public")
    return np.random.default_rng(PACK_SEED).permutation(pool)


def select(context, order, family=None, exclude_recordings=(), normal_only=False, size=PACK_SIZE):
    recordings = context.recordings[order]
    keep = np.ones(len(order), dtype=bool)
    if normal_only:
        # Only the public blocks of normal (ambient) recordings, chosen by recording, not label.
        keep &= np.char.startswith(recordings.astype(str), "ambient")
    if family is not None:
        if family not in data.FAMILIES:
            raise ValueError(f"Unknown attack family {family}.")
        keep &= ~np.char.startswith(recordings.astype(str), family)
    if exclude_recordings:
        keep &= ~np.isin(recordings, list(exclude_recordings))
    chosen = order[keep][:size]
    if len(chosen) != size:
        raise ValueError("Not enough public windows for the registered pack size.")
    return np.sort(chosen)


class FrozenFM:
    """Fixed Teacher: grouped-mask Top-5 scores and mean-pooled last-layer message features."""

    def __init__(self, name=data.TEACHER, weight_sha=data.TEACHER_SHA256, device="cuda"):
        root = run.RUNS / name
        self.name, self.cfg = name, json.loads((root / "config.json").read_text())
        with (root / "best" / "model.safetensors").open("rb") as stream:
            self.sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if self.sha != weight_sha:
            raise ValueError("Frozen FM weights do not match their registered fingerprint.")
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
        self.teacher = mlm.Teacher(self.cfg["kind"], path=str(root / "best"), device=device)
        self.device = device

    def _seqs(self, context, ids):
        texts = run.texts(
            context.segments,
            context.table,
            ids,
            data.WINDOW,
            self.cfg["decimals"],
            self.cfg["fields"],
        )
        return mlm.encode(self.teacher.tok, texts, self.cfg["kind"], self.cfg["segments"])

    def message_nll(self, context, ids, chunk=128):
        out = []
        for first in range(0, len(ids), chunk):
            part = ids[first : first + chunk]
            nll, _ = mlm.score_grouped_stats(
                self.teacher, self._seqs(context, part), len(part), data.WINDOW, seqs_per_batch=8
            )
            if not np.isfinite(nll).all():
                raise ValueError("The FM did not score every frame.")
            out.append(nll.astype(np.float32))
            print(f"FM scored {min(first + chunk, len(ids))}/{len(ids)} windows.", flush=True)
        return np.concatenate(out) if out else np.empty((0, data.WINDOW), np.float32)

    @torch.no_grad()
    def message_features(self, context, ids, sink, chunk=32, seqs_per_batch=16):
        """Write [len(ids), 128, 768] float16 features into ``sink`` (an array or memmap)."""
        self.teacher.model.eval()
        pad = self.teacher.pad_id
        for first in range(0, len(ids), chunk):
            part = ids[first : first + chunk]
            seqs = self._seqs(context, part)
            acc = torch.zeros(len(part) * data.WINDOW, HIDDEN, device=self.device)
            cnt = torch.zeros(len(part) * data.WINDOW, device=self.device)
            for b in range(0, len(seqs), seqs_per_batch):
                batch = seqs[b : b + seqs_per_batch]
                tokens = torch.from_numpy(mlm.pad([s.ids for s in batch], pad)).to(self.device)
                owner = mlm.pad([s.msg.astype(np.int64) for s in batch], -1)
                wins = np.array([s.win for s in batch])[:, None]
                valid = owner >= 0
                flat = torch.from_numpy((wins * data.WINDOW + owner)[valid]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    hidden = self.teacher.hidden(tokens, (tokens != pad).long())
                picked = hidden[torch.from_numpy(valid).to(self.device)].float()
                acc.index_add_(0, flat, picked)
                cnt.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
            if bool((cnt == 0).any()):
                raise ValueError("A CAN frame received no FM tokens.")
            sink[first : first + len(part)] = (
                (acc / cnt[:, None]).reshape(len(part), data.WINDOW, HIDDEN).half().cpu().numpy()
            )
            print(f"FM features {min(first + chunk, len(ids))}/{len(ids)} windows.", flush=True)


def fit_pca(rows, dims):
    """Streaming PCA over blocks of [n, d] rows. Returns mean, components, scale, share."""
    total, s1, s2 = 0, None, None
    for block in rows:
        block = np.asarray(block, dtype=np.float64)
        if s1 is None:
            s1, s2 = np.zeros(block.shape[1]), np.zeros((block.shape[1], block.shape[1]))
        total += len(block)
        s1 += block.sum(axis=0)
        s2 += block.T @ block
    mean = s1 / total
    cov = (s2 - total * np.outer(mean, mean)) / (total - 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if values[dims - 1] <= 0:
        raise ValueError("PCA has fewer informative components than requested.")
    return (
        mean.astype(np.float32),
        vectors[:, :dims].astype(np.float32),
        np.sqrt(values[:dims]).astype(np.float32),
        float(values[:dims].sum() / values[values > 0].sum()),
    )


def project(x, mean, components, scale):
    return ((np.asarray(x, np.float32) - mean) @ components) / scale


def _blocks(features, rows, size=256):
    for first in range(0, len(rows), size):
        yield features[rows[first : first + size]].reshape(-1, HIDDEN)


def _window_means(features, rows, size=256):
    for first in range(0, len(rows), size):
        yield features[rows[first : first + size]].astype(np.float32).mean(axis=1)


def file_bytes(path):
    return path.stat().st_size


def materialize(context, fm_name, fm_sha, ids, positions, nll, features, out, meta):
    """Write one pack from the union caches. ``positions`` maps pack windows to cache rows."""
    out.mkdir(parents=True)
    raw = context.raw(ids)
    save_npz(out / "windows.npz", **raw)
    top5 = screen.window_scores(nll[positions], k=5).astype(np.float32)
    seen = context.public_normal[ids]
    save_npz(out / "fm_scores.npz", window_uid=ids, score_top5=top5, teacher_seen=seen)
    save_npz(out / "fm_msg_nll.npz", window_uid=ids, msg_nll=nll[positions].astype(np.float32))
    msg_mean, msg_comp, msg_scale, msg_share = fit_pca(_blocks(features, positions), MSG_DIMS)
    win_mean, win_comp, win_scale, win_share = fit_pca(_window_means(features, positions), WIN_DIMS)
    msg = np.empty((len(ids), data.WINDOW, MSG_DIMS), np.float16)
    win = np.empty((len(ids), WIN_DIMS), np.float16)
    for first in range(0, len(ids), 256):
        rows = positions[first : first + 256]
        block = features[rows].astype(np.float32)
        msg[first : first + len(rows)] = project(block, msg_mean, msg_comp, msg_scale)
        win[first : first + len(rows)] = project(block.mean(axis=1), win_mean, win_comp, win_scale)
    save_npz(out / "fm_feat_msg32.npz", window_uid=ids, feat=msg)
    save_npz(out / "fm_feat_win64.npz", window_uid=ids, feat=win)
    save_npz(
        out / "pca.npz",
        msg_mean=msg_mean,
        msg_components=msg_comp,
        msg_scale=msg_scale,
        win_mean=win_mean,
        win_components=win_comp,
        win_scale=win_scale,
    )
    labels = context.table["label"][ids] > 0
    save_npz(
        out / "labels.npz",
        window_uid=ids,
        is_attack=labels,
        family=context.families(ids),
        recording_group=context.groups[ids],
    )
    rec, counts = np.unique(context.recordings[ids], return_counts=True)
    fam, fam_counts = np.unique(context.families(ids), return_counts=True)
    manifest = {
        **meta,
        "commit": run.commit(),
        "window_table_hash": context.hash,
        "fm": fm_name,
        "fm_sha256": fm_sha,
        "pack_size": len(ids),
        "pack_seed": PACK_SEED,
        "window_uid_sha256": data.uid_digest(ids),
        "teacher_seen": int(seen.sum()),
        "recordings": dict(zip(rec.tolist(), counts.tolist(), strict=True)),
        "evaluation_only_label_counts": dict(zip(fam.tolist(), fam_counts.tolist(), strict=True)),
        "attack_windows_evaluation_only": int(labels.sum()),
        "pca_explained_share": {"msg32": msg_share, "win64": win_share},
        "score_mean": float(top5.mean()),
        "score_std": float(top5.std()),
    }
    manifest["bytes"] = {
        name: file_bytes(out / name)
        for name in ("windows.npz", "fm_scores.npz", "fm_feat_msg32.npz", "fm_feat_win64.npz")
    }
    data.write_json(out / "manifest.json", manifest)
    print(f"{out.name}: {len(ids)} windows, {int(labels.sum())} attack (evaluation only).")


def load_cache(paths):
    uids, rows = [], []
    for path in paths or ():
        with np.load(path) as z:
            uids.append(z["window_uid"])
            rows.append(z["msg_nll"])
    if not uids:
        return np.empty(0, np.int64), np.empty((0, data.WINDOW), np.float32)
    return np.concatenate(uids), np.concatenate(rows)


def build(args):
    context = data.RoadWindows.load()
    order = public_order(context)
    exclude = tuple(args.exclude_recordings or ())
    if args.ids_file:
        # Reference pack with a given window list (e.g. the label-stratified P0 of 2.3-1).
        with np.load(args.ids_file) as given:
            plans = {args.ids_name: np.sort(given["window_uid"])}
    elif args.normal_only:
        plans = {"normal": select(context, order, normal_only=True)}
    else:
        names = ["all", *data.FAMILIES] if not exclude else ["holdout"]
        plans = {
            name: select(
                context,
                order,
                None if name in ("all", "holdout") else name,
                exclude,
                size=args.size,
            )
            for name in names
        }
    for name, ids in plans.items():
        context.validate_training(ids, "public")
        if exclude and np.isin(context.recordings[ids], exclude).any():
            raise ValueError(f"{name} pack contains an excluded recording.")
    union = np.unique(np.concatenate(list(plans.values())))
    if args.from_cache:
        from_cache(args, context, plans, union)
        return
    fm = FrozenFM(args.fm, args.fm_sha)
    nll = np.full((len(union), data.WINDOW), np.nan, np.float32)
    if args.fm == data.TEACHER:
        cache_uid, cache_nll = load_cache(args.score_cache)
        found = np.isin(union, cache_uid)
        lookup = {u: i for i, u in enumerate(cache_uid.tolist())}
        nll[found] = cache_nll[[lookup[u] for u in union[found].tolist()]]
    else:
        found = np.zeros(len(union), dtype=bool)
    print(
        f"Union {len(union)} windows; {int(found.sum())} reuse cached FM message NLL.", flush=True
    )
    nll[~found] = fm.message_nll(context, union[~found])
    rng = np.random.default_rng(AUDIT_SEED)
    audit = rng.choice(len(union), 8, replace=False)
    fresh = fm.message_nll(context, union[audit])
    error = float(
        np.max(np.abs(screen.window_scores(fresh, k=5) - screen.window_scores(nll[audit], k=5)))
    )
    if error > 0.0005:
        raise ValueError(f"FM Top-5 audit failed: maximum absolute error {error}.")
    args.out.mkdir(parents=True)
    cache = np.lib.format.open_memmap(
        args.out / "features-cache.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(union), 128, HIDDEN),
    )
    fm.message_features(context, union, cache)
    cache.flush()
    save_npz(args.out / "message-nll-union.npz", window_uid=union, msg_nll=nll)
    position = {u: i for i, u in enumerate(union.tolist())}
    for name, ids in plans.items():
        rows = np.array([position[u] for u in ids.tolist()])
        meta = {
            "kind": "given-list"
            if args.ids_file
            else ("normal-recordings-only" if args.normal_only else "label-free"),
            "ids_file": str(args.ids_file) if args.ids_file else None,
            "held_family": name if name in data.FAMILIES else None,
            "excluded_recordings": list(exclude),
            "audit_union_rows": audit.tolist(),
            "audit_max_top5_error": error,
            "cached_union_rows": int(found.sum()),
        }
        materialize(context, fm.name, fm.sha, ids, rows, nll, cache, args.out / name, meta)


def from_cache(args, context, plans, union):
    """2.3-17: build packs from an earlier build's caches (FM NLL and features), no FM run."""
    src = args.from_cache
    source = json.loads((src / "all" / "manifest.json").read_text(encoding="utf-8"))
    if (source["fm"], source["fm_sha256"]) != (args.fm, args.fm_sha):
        raise ValueError("The cached packs were built with a different FM.")
    with np.load(src / "message-nll-union.npz") as z:
        cached, nll = z["window_uid"], z["msg_nll"]
    if not np.isin(union, cached).all():
        raise ValueError("Some windows are not in the cache; build them with the FM instead.")
    features = np.load(src / "features-cache.npy", mmap_mode="r")
    if features.shape[0] != len(cached):
        raise ValueError("Feature cache and NLL cache differ in length.")
    args.out.mkdir(parents=True)
    position = {u: i for i, u in enumerate(cached.tolist())}
    for name, ids in plans.items():
        rows = np.array([position[u] for u in ids.tolist()])
        meta = {
            "kind": "label-free",
            "ids_file": None,
            "held_family": name if name in data.FAMILIES else None,
            "excluded_recordings": [],
            "from_cache": str(src),
            "from_cache_union_windows": int(len(cached)),
        }
        materialize(context, args.fm, args.fm_sha, ids, rows, nll, features, args.out / name, meta)


def add_msg_nll(args):
    """2.3-17: add fm_msg_nll.npz (per-message FM NLL) to packs built before 2.3-17."""
    with np.load(args.union) as z:
        cached, nll = z["window_uid"], z["msg_nll"]
    position = {u: i for i, u in enumerate(cached.tolist())}
    for pack in args.packs:
        out = pack / "fm_msg_nll.npz"
        if out.exists():
            raise FileExistsError(out)
        manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
        with np.load(pack / "fm_scores.npz") as z:
            uids, top5 = z["window_uid"], z["score_top5"]
        if data.uid_digest(uids) != manifest["window_uid_sha256"]:
            raise ValueError(f"{pack}: windows differ from the manifest.")
        rows = nll[[position[u] for u in uids.tolist()]].astype(np.float32)
        error = float(np.max(np.abs(screen.window_scores(rows, k=5) - top5)))
        if error > 1e-5:
            raise ValueError(f"{pack}: cached NLL does not reproduce the pack scores ({error}).")
        save_npz(out, window_uid=uids, msg_nll=rows)
        print(f"{pack.name}: added per-message NLL for {len(uids)} windows (max error {error}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--fm", default=data.TEACHER)
    b.add_argument("--fm-sha", default=data.TEACHER_SHA256)
    b.add_argument("--score-cache", type=Path, nargs="*")
    b.add_argument("--exclude-recordings", nargs="*")
    b.add_argument("--ids-file", type=Path, help="npz with window_uid for a given-list pack")
    b.add_argument("--ids-name", default="P0")
    b.add_argument(
        "--normal-only", action="store_true", help="pack from public normal recordings only"
    )
    b.add_argument("--size", type=int, default=PACK_SIZE, help="2.3-17: windows per pack")
    b.add_argument("--from-cache", type=Path, help="2.3-17: reuse this build's FM caches")
    m = sub.add_parser("add-msg-nll")
    m.add_argument("--union", type=Path, required=True, help="message-nll-union.npz of the build")
    m.add_argument("packs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.operation == "add-msg-nll":
        add_msg_nll(args)
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    build(args)


if __name__ == "__main__":
    main()
