"""2.3-11 centralized training: FM-guided self-supervised Students and their baselines.

Groups (registered in docs/steps/2.3-11-student-fm-guided-preregistration.md):
S1 local masked filling only; S1+score adds FM score distillation; S1+feat adds FM feature
distillation; main adds both; C adds true labels instead of the FM (reference only); LSTM
predicts the next frame. No group fills in knowledge-pack windows, because the pack contains
attack windows. Deployment fuses the filling score and the score head through calibration
percentiles (half A) and takes the q99 of the fused score on calibration half B.

2.3-17 adds three variants of the final Student (docs/steps/2.3-17-student-rerun.md): score-only
(FM score distillation without local filling; the score head alone is the detector),
main+packfill (main plus masked filling on knowledge-pack windows) and main-dense (main with a
per-message score head that learns the FM's per-message NLL; window score = Top-5 mean).
2.3-19 adds S1+dense: the same per-message score head without feature distillation.

2.3-20 adds three explanatory variants (docs/steps/2.3-20-student-why.md): S1+pool (the
per-message head and Top-5 mean of S1+dense, but trained on one FM score per window),
main-dense-nofill (main-dense without local filling; the score head alone is the detector) and
``--pack-subset`` (keep only the pack windows the FM never trained on, or a random subset of the
same size).

2.3-21 (docs/steps/2.3-21-student-score-only.md) adds S1+dense-nofill (S1+dense without local
filling, on the schedule of main-dense-nofill), opens ``--pack-subset`` to S1+dense and adds
``attack5`` and ``attack1``: every normal pack window plus a random part of the attack windows, so
that attacks are 5% or 1% of the pack. Only the choice of windows reads the pack labels; the
Student never sees them.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from canfl.student import data
from canfl.student.model import BYTE_PAD, MAX_DLC, Student, Windows, random_mask
from canfl.student.prepare import save_npz
from canfl.teacher import road, run, screen

GROUPS = {
    # name: (score distillation, feature distillation, true labels, LSTM)
    "S1": (False, False, False, False),
    "S1+score": (True, False, False, False),
    "S1+feat": (False, True, False, False),
    "main": (True, True, False, False),
    "C": (False, False, True, False),
    "LSTM": (False, False, False, True),
    "score-only": (True, False, False, False),
    "main+packfill": (True, True, False, False),
    "main-dense": (True, True, False, False),
    "S1+dense": (True, False, False, False),
    "S1+pool": (True, False, False, False),
    "main-dense-nofill": (True, True, False, False),
    "S1+dense-nofill": (True, False, False, False),
}
# 2.3-17, 2.3-20, 2.3-21: no local filling; fusion uses the score head only
NO_LOCAL = ("score-only", "main-dense-nofill", "S1+dense-nofill")
PACK_FILL = ("main+packfill",)  # 2.3-17: masked filling on knowledge-pack windows as well
# 2.3-17, 2.3-19, 2.3-20, 2.3-21: per-message FM score distillation
DENSE = ("main-dense", "S1+dense", "main-dense-nofill", "S1+dense-nofill")
POOLED = ("S1+pool",)  # 2.3-20: per-message head, but one FM score per window as the target
SUBSET_GROUPS = ("S1+score", "S1+dense")  # 2.3-20, 2.3-21: groups that may use ``--pack-subset``
SUBSET_SEED = 2314  # 2.3-20: the random pack subset of ``--pack-subset matched``
ATTACK_SEED = 2315  # 2.3-21: the attack windows kept by ``--pack-subset attack5`` and ``attack1``
ATTACK_SHARES = {"attack5": 0.05, "attack1": 0.01}
NORMAL_ONLY = "normal"  # 2.3-23: --pack-subset that keeps no attack window at all
# 2.3-23: the Teacher's highest-scoring 5% of the pack windows carry 17.6% of the score loss
WEIGHT_SHARE, WEIGHT_MASS = 0.05, 0.176
WEIGHTED = ("S1+dense", "attack1")  # the only registered use: (group, --pack-subset)
SIZES = {"S": (64, 2), "M": (128, 4)}
FEATS = {"msg32": 32, "win64": 64}
LOCAL_PASS = 3519  # 112,613 local windows: 3,518 batches of 32 and a final batch of 37
LONG = 3 * LOCAL_PASS
PHASE2 = 2048
CAL_SEED = 2312
LSTM_HIDDEN = 96


class FMStudent(Student):
    """Student with an optional FM feature head on top of the shared encoder."""

    def __init__(self, n_ids, *, width, layers, feat=None, dense=False):
        super().__init__(n_ids, width=width, layers=layers)
        self.feat = feat
        self.feat_head = nn.Linear(width, FEATS[feat]) if feat else None
        self.dense = dense

    def pack_outputs(self, x: Windows, messages=False):
        hidden = self.features(x)
        pooled = hidden.mean(dim=1)
        msg = None
        if self.dense:
            # 2.3-17 main-dense: one score per message, window score = Top-5 mean (like the FM)
            msg = self.score_head(hidden).squeeze(-1)
            score = msg.topk(5, dim=1).values.mean(dim=1)
        else:
            score = self.score_head(pooled).squeeze(-1)
        feat = None
        if self.feat == "msg32":
            feat = self.feat_head(hidden)
        elif self.feat == "win64":
            feat = self.feat_head(pooled)
        return (score, feat, msg) if messages else (score, feat)


class NextFrameLSTM(nn.Module):
    """Unidirectional LSTM that predicts frame t+1 (ID and valid bytes) from frames <= t."""

    def __init__(self, n_ids, hidden=LSTM_HIDDEN):
        super().__init__()
        self.ids = nn.Embedding(n_ids + 1, 24)
        self.bytes = nn.Embedding(BYTE_PAD + 1, 8, padding_idx=BYTE_PAD)
        self.dlc = nn.Embedding(MAX_DLC + 1, 4)
        self.project = nn.Linear(24 + 8 * 8 + 4 + 2, 64)
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.id_head = nn.Linear(hidden, n_ids + 1)
        self.byte_features = nn.Linear(hidden, 8 * 16)
        self.byte_head = nn.Linear(16, BYTE_PAD)

    def frame_nll(self, x: Windows) -> torch.Tensor:
        token = torch.cat(
            (self.ids(x.ids), self.bytes(x.payload).flatten(2), self.dlc(x.dlc), x.timing),
            dim=-1,
        )
        out, _ = self.lstm(self.project(token))
        out = out[:, :-1]
        ids, payload, dlc = x.ids[:, 1:], x.payload[:, 1:], x.dlc[:, 1:]
        id_loss = F.cross_entropy(self.id_head(out).transpose(1, 2), ids, reduction="none")
        logits = self.byte_head(self.byte_features(out).reshape(*out.shape[:2], MAX_DLC, 16))
        byte_loss = F.cross_entropy(
            logits.permute(0, 3, 1, 2), payload, ignore_index=BYTE_PAD, reduction="none"
        )
        return (id_loss + byte_loss.sum(dim=-1)) / (1 + dlc)

    @torch.inference_mode()
    def top5_nll(self, x: Windows) -> torch.Tensor:
        return self.frame_nll(x).topk(5, dim=1).values.mean(dim=1)


def percentiles(reference, values):
    ref = np.sort(np.asarray(reference))
    return np.searchsorted(ref, np.asarray(values), side="right") / len(ref)


def quantile_align(reference, values, low=0.5, high=0.99):
    """Uncapped linear quantile alignment (q_low -> 0, q_high -> 1; EfficientAD style)."""
    ref = np.asarray(reference, dtype=np.float64)
    q_lo, q_hi = float(np.quantile(ref, low)), float(np.quantile(ref, high))
    span = q_hi - q_lo
    if span <= 0:
        raise ValueError("Calibration quantile span must be positive.")
    return (np.asarray(values, dtype=np.float64) - q_lo) / span


def fuse(cal_a, scores, how="max", scale="q_align"):
    """Align each score on calibration half A, then fuse by max (registered) or mean.

    ``scale="q_align"`` (default, 2.3-15) uses uncapped linear quantile alignment so scores above
    ``max(cal_a)`` do not tie at 1.0 under whole-recording max pooling. ``scale="percentile"``
    reproduces the earlier bounded empirical-CDF fusion (2.3-11..14).
    """
    if scale == "q_align":
        fn = quantile_align
    elif scale == "percentile":
        fn = percentiles
    else:
        raise ValueError(f"Unsupported fusion scale: {scale}")
    parts = [fn(cal_a[key], scores[key]) for key in ("fill", "head") if key in scores]
    stacked = np.stack(parts)
    return stacked.max(axis=0) if how == "max" else stacked.mean(axis=0)


def auc_metrics(score, labels, dyno=None, ignore=()):
    normal = labels == 0
    classes = {}
    for label, name in road.ATTACKS.items():
        attack = labels == label
        if attack.any() and label not in ignore:
            classes[name] = screen._auc(score[normal], score[attack])
    out = {"macro_auc": float(np.mean(list(classes.values()))), "per_class": classes}
    if dyno is not None:
        bench = normal & dyno
        out["dyno_macro_auc"] = float(
            np.mean(
                [
                    screen._auc(score[bench], score[labels == k])
                    for k in road.ATTACKS
                    if (labels == k).any() and k not in ignore
                ]
            )
        )
        out["road_vs_dyno_normal_auc"] = screen._auc(score[bench], score[normal & ~dyno])
    return out


@torch.inference_mode()
def score_windows(model, windows, device, head, batch=128, fill=True):
    """Filling score (Top-5 masked NLL) and, with ``head``, the score head; ``fill=False``
    leaves the filling score out (2.3-17 score-only, whose filling head is never trained)."""
    model.eval()
    filled, scalar = [], []
    for start in range(0, len(windows.ids), batch):
        part = windows.take(slice(start, start + batch), device)
        if fill:
            filled.append(model.top5_nll(part).float().cpu().numpy())
        if head:
            scalar.append(model.pack_outputs(part)[0].float().cpu().numpy())
    out = {"fill": np.concatenate(filled)} if fill else {}
    if head:
        out["head"] = np.concatenate(scalar)
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite Student score.")
    return out


def calibration_halves(n):
    order = np.random.default_rng(CAL_SEED).permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2 :])


def held_labels(family):
    if family is None:
        return ()
    return tuple(k for k, n in road.ATTACKS.items() if n.removeprefix("masq_") == family)


def schedule(group, name):
    if group in NO_LOCAL:
        # 2.3-17: the score head trains from step 1 for the same total steps as schedule T
        last = LONG + PHASE2
        steps = list(range(256, last + 1, 256))
        if steps[-1] != last:
            steps.append(last)
        return last, 1, steps
    score = GROUPS[group][0] or GROUPS[group][2]
    if not score or name == "J":
        last = LONG
        every = 256 if score else LOCAL_PASS // 4
        steps = list(range(every, last + 1, every))
        if steps[-1] != last:
            steps.append(last)
        return last, 1 if score else None, steps
    last = LONG + PHASE2
    return last, LONG + 1, [LONG, *range(LONG + 128, last + 1, 128)]


def pack_subset(teacher_seen, how):
    """2.3-20: indices of the pack windows to keep. ``unseen`` keeps the windows the FM never
    trained on; ``matched`` keeps a fixed random subset of the same size (the control)."""
    seen = np.asarray(teacher_seen).astype(bool)
    unseen = np.flatnonzero(~seen)
    if not 0 < len(unseen) < len(seen):
        raise ValueError("The pack needs both FM-seen and FM-unseen windows.")
    if how == "unseen":
        return unseen
    if how == "matched":
        picked = np.random.default_rng(SUBSET_SEED).choice(len(seen), len(unseen), replace=False)
        return np.sort(picked)
    raise ValueError(f"Unsupported pack subset: {how}")


def attack_subset(is_attack, share):
    """2.3-21: indices of every normal pack window plus a fixed random part of the attack windows,
    so that attacks are ``share`` of the windows that are left."""
    attack = np.asarray(is_attack).astype(bool)
    normals, attacks = np.flatnonzero(~attack), np.flatnonzero(attack)
    if not len(normals) or not len(attacks):
        raise ValueError("The pack needs both normal and attack windows.")
    count = round(len(normals) * share / (1 - share))
    if not 0 < count <= len(attacks):
        raise ValueError(f"Cannot keep {count} of {len(attacks)} attack windows.")
    kept = np.random.default_rng(ATTACK_SEED).choice(attacks, count, replace=False)
    return np.sort(np.concatenate([normals, kept]))


def teacher_top_weights(window_score, uids, share=WEIGHT_SHARE, mass=WEIGHT_MASS):
    """2.3-23: one weight per pack window for the score loss, from the Teacher's window score only.

    The ``round(share * n)`` windows with the highest score (ties: lower window uid first) carry
    ``mass`` of the total weight; the weights average 1. Returns (weights float32, top indices).
    """
    score, uids = np.asarray(window_score, np.float64), np.asarray(uids)
    n, top = len(score), round(share * len(score))
    if score.shape != uids.shape or score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("Teacher window scores must be finite, one per window.")
    if len(set(uids.tolist())) != n or not 0 < top < n:
        raise ValueError("Weighting needs distinct windows and a top group that is a proper part.")
    first = np.lexsort((uids, -score))[:top]
    weights = np.full(n, (1 - mass) * n / (n - top), np.float32)
    weights[first] = mass * n / top
    return weights, np.sort(first)


def choose_windows(pack, uids, how):
    """``--pack-subset`` → (indices of the pack windows to keep, config fields to record)."""
    if how == NORMAL_ONLY:  # 2.3-23: every normal pack window and no attack window
        labels = data.read_npz(
            pack / "labels.npz", ("window_uid", "is_attack", "family", "recording_group")
        )
        np.testing.assert_array_equal(labels["window_uid"], uids)
        keep = np.flatnonzero(~labels["is_attack"].astype(bool))
        if not 0 < len(keep) < len(uids):
            raise ValueError("The pack needs both normal and attack windows.")
        extra = {"pack_attack_windows": 0}
    elif how in ATTACK_SHARES:
        labels = data.read_npz(
            pack / "labels.npz", ("window_uid", "is_attack", "family", "recording_group")
        )
        np.testing.assert_array_equal(labels["window_uid"], uids)
        keep = attack_subset(labels["is_attack"], ATTACK_SHARES[how])
        kept = labels["family"][keep[labels["is_attack"][keep].astype(bool)]]
        families, counts = np.unique(kept, return_counts=True)  # sorted by name
        extra = {
            "pack_attack_windows": len(kept),
            "pack_attack_families": dict(
                zip(families.astype(str).tolist(), counts.tolist(), strict=True)
            ),
        }
    else:
        scores = data.read_npz(pack / "fm_scores.npz", ("window_uid", "score_top5", "teacher_seen"))
        np.testing.assert_array_equal(scores["window_uid"], uids)
        keep, extra = pack_subset(scores["teacher_seen"], how), {}
    return keep, {"pack_subset": how, "pack_windows": len(keep), **extra}


def load_windows(path, vocab, extra=()):
    raw = data.read_npz(path, ("window_uid", *data.WINDOW_FIELDS, *extra))
    return data.encode(raw, vocab), raw


def train(args):
    score_on, feat_on, label_on, is_lstm = GROUPS[args.group]
    use_fill, dense = args.group not in NO_LOCAL, args.group in DENSE
    message_head = dense or args.group in POOLED
    if args.pack_subset and (args.shuffle_targets is not None or args.group not in SUBSET_GROUPS):
        raise ValueError(
            f"--pack-subset is registered for {' and '.join(SUBSET_GROUPS)} without shuffling only."
        )
    weighted = getattr(args, "score_weight", None)
    if weighted and (
        (args.group, args.pack_subset) != WEIGHTED
        or args.shuffle_targets is not None
        or args.held_family
    ):
        raise ValueError(
            "--score-weight is registered for S1+dense with --pack-subset attack1 only."
        )
    commit = run.commit()
    if not args.smoke and (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)):
        raise ValueError("Formal training requires an exported clean Git commit.")
    if feat_on != bool(args.feat):
        raise ValueError("--feat is required exactly for groups with feature distillation.")
    if is_lstm and args.size != "S":
        raise ValueError("The LSTM baseline is registered at the S size only.")
    device = torch.device(args.device)
    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    local, local_raw = load_windows(args.shared / "local.npz", vocab)
    if not args.smoke and data.uid_digest(local_raw["window_uid"]) != shared["local_uid_sha256"]:
        raise ValueError("Local window order differs from the registered manifest.")
    del local_raw
    dev, dev_raw = load_windows(args.shared / "dev.npz", vocab, ("label", "recording_group"))
    dev_labels = dev_raw["label"]
    dyno = np.asarray(shared["development_dyno"], dtype=bool)
    cal, cal_raw = load_windows(args.calibration, vocab, ("label", "recording_group"))
    if not np.all(cal_raw["label"] == 0):
        raise ValueError("Calibration windows must be normal.")
    half_a, half_b = calibration_halves(len(cal.ids))
    cal_a = Windows(*(t[half_a] for t in cal))
    cal_b = Windows(*(t[half_b] for t in cal))
    if args.exclude_dev_recordings:
        keep = ~np.isin(dev_raw["recording_group"], args.exclude_dev_recordings) | (dev_labels > 0)
        dev = Windows(*(t[keep] for t in dev))
        dev_labels, dyno = dev_labels[keep], dyno[keep]
    pack_meta, pack, target, feat_target, window_weight = None, None, None, None, None
    if score_on or feat_on or label_on:
        pack_meta = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
        pack, pack_raw = load_windows(args.pack / "windows.npz", vocab)
        uids = pack_raw["window_uid"]
        if data.uid_digest(uids) != pack_meta["window_uid_sha256"]:
            raise ValueError("Pack windows differ from their manifest.")
        if score_on and dense:
            msg = data.read_npz(args.pack / "fm_msg_nll.npz", ("window_uid", "msg_nll"))
            np.testing.assert_array_equal(msg["window_uid"], uids)
            raw_target = msg["msg_nll"].astype(np.float32)
            if not np.isfinite(raw_target).all():
                raise ValueError("Per-message FM targets must be finite.")
            target = (raw_target - raw_target.mean()) / raw_target.std()
        elif score_on:
            scores = data.read_npz(
                args.pack / "fm_scores.npz", ("window_uid", "score_top5", "teacher_seen")
            )
            np.testing.assert_array_equal(scores["window_uid"], uids)
            raw_target = scores["score_top5"].astype(np.float32)
            target = (raw_target - raw_target.mean()) / raw_target.std()
        if label_on:
            labels = data.read_npz(
                args.pack / "labels.npz", ("window_uid", "is_attack", "family", "recording_group")
            )
            np.testing.assert_array_equal(labels["window_uid"], uids)
            target = labels["is_attack"].astype(np.float32)
        if feat_on:
            feats = data.read_npz(args.pack / f"fm_feat_{args.feat}.npz", ("window_uid", "feat"))
            np.testing.assert_array_equal(feats["window_uid"], uids)
            feat_target = torch.as_tensor(feats["feat"].astype(np.float32))
        if args.shuffle_targets is not None:
            # Negative control: one permutation detaches every FM target from its window.
            perm = np.random.default_rng(args.shuffle_targets).permutation(len(uids))
            if target is not None:
                target = target[perm]
            if feat_target is not None:
                feat_target = feat_target[torch.as_tensor(perm)]
        if args.pack_subset:
            keep, subset = choose_windows(args.pack, uids, args.pack_subset)
            pack = Windows(*(t[torch.as_tensor(keep)] for t in pack))
            raw_target = raw_target[keep]
            target = (raw_target - raw_target.mean()) / raw_target.std()
        if weighted:
            scores = data.read_npz(
                args.pack / "fm_scores.npz", ("window_uid", "score_top5", "teacher_seen")
            )
            np.testing.assert_array_equal(scores["window_uid"], uids)
            window_weight, top = teacher_top_weights(scores["score_top5"][keep], uids[keep])
            subset |= {
                "score_weight": weighted,
                "score_weight_top_windows": len(top),
                "score_weight_values": sorted({float(w) for w in window_weight}, reverse=True),
                "score_weight_top_uid_sha256": data.uid_digest(uids[keep][top]),
            }
            window_weight = torch.as_tensor(window_weight)
        if target is not None:
            target = torch.as_tensor(target)
    torch.manual_seed(args.seed)
    width, layers = SIZES[args.size]
    if is_lstm:
        model = NextFrameLSTM(len(vocab)).to(device)
    else:
        model = FMStudent(
            len(vocab), width=width, layers=layers, feat=args.feat, dense=message_head
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    last, score_from, checkpoints = schedule(args.group, args.schedule)
    if args.smoke:
        last, checkpoints = 4, [2, 4]
        score_from = 1 if score_from else None
    head = (score_on or label_on) and not is_lstm
    params = sum(p.numel() for p in model.parameters())
    config = {
        "group": args.group,
        "size": args.size,
        "feat": args.feat,
        "schedule": args.schedule,
        "seed": args.seed,
        "smoke": args.smoke,
        "commit": commit,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "parameters": params,
        "pack": str(args.pack) if pack is not None else None,
        "pack_uid_sha256": pack_meta["window_uid_sha256"] if pack_meta else None,
        "pack_fm_sha256": pack_meta["fm_sha256"] if pack_meta else None,
        "held_family": args.held_family,
        "shuffle_targets_seed": args.shuffle_targets,
        "local_fill": use_fill,
        "pack_fill": args.group in PACK_FILL,
        "dense": message_head,
        "select_scale": args.select_scale,
        "exclude_dev_recordings": args.exclude_dev_recordings,
        "local_uid_sha256": shared["local_uid_sha256"],
        "steps": last,
        "score_from_step": score_from,
        "checkpoints": checkpoints,
        "loss_weights": {"beta": 1.0, "gamma": 1.0},
        "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.01, "clip": 1.0},
        "seeds": {"init": args.seed, "local_mask": args.seed + 10, "pack_order": args.seed + 30},
        "calibration_seed": CAL_SEED,
        "local_windows": len(local.ids),
        "local_batches_per_pass": len(local.ids) // data.BATCH,
    }
    if args.pack_subset:  # 2.3-20, 2.3-21: every other run keeps the registered config fields
        config |= subset
    args.out.mkdir(parents=True)
    data.write_json(args.out / "config.json", config)
    mask_rng = torch.Generator().manual_seed(args.seed + 10)
    order_rng = torch.Generator().manual_seed(args.seed + 30)
    pack_mask_rng = torch.Generator().manual_seed(args.seed + 20)  # only main+packfill uses it
    batches = None
    if pack is not None:

        def pack_batches():
            while True:
                yield from torch.randperm(len(pack.ids), generator=order_rng).split(data.BATCH)

        batches = pack_batches()
    ignore = held_labels(args.held_family)
    history, logs = {}, []
    started = time.monotonic()
    # Batches per pass over the local pool; the last batch of a pass takes the remainder
    # (112,613 windows: 3,519 batches, the last one has 37 windows, as in experiment 3).
    per_pass = len(local.ids) // data.BATCH
    for step in range(1, last + 1):
        model.train()
        terms = {}
        if use_fill:
            local_step = (step - 1) % per_pass
            begin = local_step * data.BATCH
            end = len(local.ids) if local_step == per_pass - 1 else begin + data.BATCH
            batch = local.take(slice(begin, end), device)
            if is_lstm:
                terms["local_next"] = model.frame_nll(batch).mean()
            else:
                mask = random_mask(len(batch.ids), mask_rng, device)
                terms["local_mlm"] = model.masked_nll(batch, mask).mean()
        if batches is not None:
            idx = next(batches)
            part = pack.take(idx, device)
            score, feat, msg = model.pack_outputs(part, messages=True)
            if args.group in PACK_FILL:
                pack_mask = random_mask(len(part.ids), pack_mask_rng, device)
                terms["pack_mlm"] = model.masked_nll(part, pack_mask).mean()
            if feat_on:
                terms["fm_feat"] = F.mse_loss(feat, feat_target[idx].to(device))
            if (score_on or label_on) and step >= score_from:
                goal = target[idx].to(device)
                if dense and window_weight is not None:
                    # 2.3-23: each window's mean squared error times its weight; the weights
                    # average 1 over the pack and are not renormalised inside a batch
                    per_window = F.mse_loss(msg, goal, reduction="none").mean(dim=1)
                    terms["fm_score_msg"] = (per_window * window_weight[idx].to(device)).mean()
                elif dense:
                    terms["fm_score_msg"] = F.mse_loss(msg, goal)
                elif score_on:
                    terms["fm_score"] = F.mse_loss(score, goal)
                else:
                    terms["label_bce"] = F.binary_cross_entropy_with_logits(score, goal)
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step in checkpoints:
            logs.append({"step": step, **{k: float(v.detach()) for k, v in terms.items()}})
        if step in checkpoints:
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                args.out / f"step-{step}.pt",
            )
            dev_scores = score_windows(model, dev, device, head, fill=use_fill)
            ref = score_windows(model, cal_a, device, head, fill=use_fill)
            fused = fuse(ref, dev_scores, scale=args.select_scale)
            row = auc_metrics(fused, dev_labels, dyno, ignore)
            row["components"] = {
                k: auc_metrics(v, dev_labels, dyno, ignore) for k, v in dev_scores.items()
            }
            history[step] = row
            save_npz(
                args.out / f"dev-step-{step}.npz", labels=dev_labels, fused=fused, **dev_scores
            )
            print(
                f"{args.group} {args.size} seed={args.seed} step={step} "
                f"fused macro={row['macro_auc']:.4f} dyno={row['dyno_macro_auc']:.4f} "
                f"{ {k: round(float(v.detach()), 4) for k, v in terms.items()} }",
                flush=True,
            )
    selected = max(history, key=lambda s: (history[s]["macro_auc"], -s))
    for step in checkpoints:
        if step not in (selected, last):
            (args.out / f"step-{step}.pt").unlink()
    model.load_state_dict(torch.load(args.out / f"step-{selected}.pt", weights_only=True))
    dev_scores = score_windows(model, dev, device, head, fill=use_fill)
    ref_a = score_windows(model, cal_a, device, head, fill=use_fill)
    ref_b = score_windows(model, cal_b, device, head, fill=use_fill)
    final = {}
    for how in ("max", "mean"):
        fused_dev = fuse(ref_a, dev_scores, how, args.select_scale)
        fused_b = fuse(ref_a, ref_b, how, args.select_scale)
        threshold = float(np.quantile(fused_b, 0.99))
        row = auc_metrics(fused_dev, dev_labels, dyno, ignore)
        alarms = fused_dev > threshold
        row["q99"] = threshold
        row["fpr"] = float(alarms[dev_labels == 0].mean())
        row["tpr_per_class"] = {
            name: float(alarms[dev_labels == k].mean())
            for k, name in road.ATTACKS.items()
            if (dev_labels == k).any()
        }
        final[how] = row
    held = {}
    if ignore:
        for how in ("max", "mean"):
            fused_dev = fuse(ref_a, dev_scores, how, args.select_scale)
            normal = dev_labels == 0
            held[how] = {
                road.ATTACKS[k]: {
                    "auc": screen._auc(fused_dev[normal], fused_dev[dev_labels == k]),
                    "tpr": float((fused_dev[dev_labels == k] > final[how]["q99"]).mean()),
                }
                for k in ignore
                if (dev_labels == k).any()
            }
    torch.set_num_threads(2)
    cpu = torch.device("cpu")
    model.to(cpu)
    sample = dev.take(slice(0, 128), cpu)
    score_windows(model, sample, cpu, head, batch=32, fill=use_fill)
    timer = time.perf_counter()
    score_windows(model, sample, cpu, head, batch=32, fill=use_fill)
    cpu_ms = 1000 * (time.perf_counter() - timer) / len(sample.ids)
    summary = {
        "seconds": time.monotonic() - started,
        "parameters": params,
        "selected_step": selected,
        "development": history,
        "selected": final,
        "held_family_development": held,
        "selected_components": {
            k: auc_metrics(v, dev_labels, dyno, ignore) for k, v in dev_scores.items()
        },
        "cpu_ms_per_window": cpu_ms,
        "loss": logs,
    }
    data.write_json(args.out / "metrics.json", summary)
    print(f"{args.group} {args.size} seed={args.seed} selected {selected}; done.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--size", choices=tuple(SIZES), required=True)
    parser.add_argument("--feat", choices=tuple(FEATS))
    parser.add_argument("--schedule", choices=("J", "T"), default="J")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--held-family", choices=data.FAMILIES)
    parser.add_argument(
        "--shuffle-targets", type=int, help="negative control: permute FM targets with this seed"
    )
    parser.add_argument(
        "--pack-subset",
        choices=("unseen", "matched", *ATTACK_SHARES, NORMAL_ONLY),
        help="2.3-20: keep only FM-unseen pack windows, or a random subset of the same size; "
        "2.3-21: keep all normal windows and enough attack windows for a 5%% or 1%% share; "
        "2.3-23: keep the normal windows only",
    )
    parser.add_argument(
        "--score-weight",
        choices=("teacher-top",),
        help="2.3-23: weight the score loss of each pack window by the Teacher's window score "
        "(top 5%% of the windows carry 17.6%% of the weight); S1+dense with attack1 only",
    )
    parser.add_argument("--exclude-dev-recordings", nargs="*")
    parser.add_argument(
        "--select-scale",
        choices=("q_align", "percentile"),
        default="q_align",
        help="fusion used to pick the checkpoint (2.3-17 uses percentile, as the final Student)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
