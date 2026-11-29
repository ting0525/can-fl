"""ROAD v2 indices, frame arrays, and isolated Student training targets."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from canfl.student.model import BYTE_PAD, MAX_DLC, WINDOW, Windows
from canfl.teacher import dataset, road, run, screen

TEACHER = "scr-data-ep3-s0-20261127"
TEACHER_SHA256 = "9973f76e97fe8710c4c272a73b6313c8c266b238ea0ad7a0e547e24fef856e28"
WINDOW_FIELDS = ("ts", "can_id", "dlc", "data", "gap_ms")
NORMAL_COUNT, ATTACK_COUNT = 768, 480
BATCH = 32
STEPS = (156, 312, 468, 936)
FAMILIES = (
    "correlated_signal",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
)
GROUP_PACK_KIND = {
    "A": None,
    "A-prime": "mixed",
    "B": "mixed",
    "C": "mixed",
    "A-prime-normal": "normal",
    "E": "normal",
}
GROUP_TARGET = {"B": "teacher_scores", "E": "teacher_scores", "C": "labels"}


def uid_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class RoadWindows:
    segments: list[dataset.Segment]
    table: np.ndarray
    recordings: np.ndarray
    groups: np.ndarray
    ambient: np.ndarray
    dev: np.ndarray
    calibration: np.ndarray
    test: np.ndarray

    @classmethod
    def load(cls):
        segments, _, table = run.load(WINDOW, "v2")
        seg_idx = table["seg"]
        recordings = np.array([screen.recording(s.name) for s in segments])[seg_idx]
        groups = np.array([s.group or screen.recording(s.name) for s in segments])[seg_idx]
        ambient = run.normal_ok(segments, table, "v2")
        normal_val, test = run.eval_sets(table, ok=ambient)
        dev = np.concatenate([normal_val, run.val_attacks(table)])
        possible_cal = np.flatnonzero((table["part"] == "val") & (table["label"] == 0) & ambient)
        calibration = np.setdiff1d(possible_cal, normal_val)
        if (len(dev), len(calibration), len(test)) != (1760, 8334, 3090):
            raise ValueError("ROAD v2 development, calibration or test counts changed.")
        return cls(segments, table, recordings, groups, ambient, dev, calibration, test)

    @property
    def hash(self):
        return hashlib.sha256(self.table.tobytes()).hexdigest()

    @property
    def public_normal(self):
        return (self.table["part"] == "public") & (self.table["label"] == 0) & self.ambient

    def vocab(self):
        ids: set[int] = set()
        for row in self.table[self.public_normal]:
            start = int(row["start"])
            frames = self.segments[int(row["seg"])].frames
            ids.update(frames.can_id[start : start + WINDOW].tolist())
        return np.array(sorted(ids), dtype=np.int64)

    def raw(self, ids):
        frames, gaps = [], []
        for row in self.table[ids]:
            seg, start = int(row["seg"]), int(row["start"])
            frames.append(dataset.window_frames(self.segments, seg, start, WINDOW))
            gaps.append(self.segments[seg].gaps[start : start + WINDOW])
        values = {
            key: np.stack([getattr(frame, key) for frame in frames]) for key in WINDOW_FIELDS[:-1]
        }
        return {"window_uid": np.asarray(ids), **values, "gap_ms": np.stack(gaps)}

    def validate_training(self, ids, part):
        if len(ids) != len(np.unique(ids)) or not np.all(self.table["part"][ids] == part):
            raise ValueError(f"Duplicate or non-{part} training window.")
        used_for_eval = np.concatenate([self.dev, self.calibration, self.test])
        if np.intersect1d(ids, used_for_eval).size:
            raise ValueError("Training windows overlap development, calibration or test.")
        attacks = self.table["label"] > 0
        if set(self.groups[ids[attacks[ids]]]) & set(
            self.groups[used_for_eval[attacks[used_for_eval]]]
        ):
            raise ValueError("Training and evaluation attack recordings overlap.")

    def families(self, ids):
        names = {0: "normal", **road.ATTACKS}
        return np.array([names[int(v)].removeprefix("masq_") for v in self.table["label"][ids]])

    def pack_indices(self, mixed, kind, family=None):
        mixed = np.asarray(mixed, dtype=np.int64)
        self.validate_training(mixed, "public")
        labels = self.table["label"]
        normal, attack = mixed[labels[mixed] == 0], mixed[labels[mixed] > 0]
        if (len(normal), len(attack)) != (NORMAL_COUNT, ATTACK_COUNT):
            raise ValueError("Historical knowledge pack counts changed.")
        if kind == "mixed" and family is None:
            return mixed.copy()
        allowed = np.ones(len(self.table), dtype=bool)
        allowed[mixed] = False
        rng = np.random.default_rng(3)
        if kind == "normal" and family is None:
            dyno = np.array([getattr(s, "dyno", False) is True for s in self.segments])
            dyno = dyno[self.table["seg"]]
            extras = []
            for category in (False, True):
                fraction = np.mean(dyno[normal] == category)
                count = round(ATTACK_COUNT * fraction)
                pool = np.flatnonzero(allowed & self.public_normal & (dyno == category))
                extras.append(rng.choice(pool, count, replace=False))
            ids = np.concatenate([normal, *extras])
            if len(ids) != NORMAL_COUNT + ATTACK_COUNT:
                raise ValueError("Normal replacement count mismatch.")
            return np.sort(ids)
        if kind != "mixed" or family not in FAMILIES:
            raise ValueError(f"Unsupported public pack {kind}/{family}.")
        removed = self.families(attack) == family
        if not np.any(removed):
            raise ValueError(f"{family} does not appear in the historical mixed pack.")
        held_groups = np.unique(self.groups[attack[removed]])
        pool = np.flatnonzero(
            allowed
            & (self.table["part"] == "public")
            & (labels > 0)
            & ~np.isin(self.groups, held_groups)
        )
        pool = pool[self.families(pool) != family]
        substitute = rng.choice(pool, int(removed.sum()), replace=False)
        ids = np.sort(np.concatenate([normal, attack[~removed], substitute]))
        if family in self.families(ids) or np.isin(self.groups[ids], held_groups).any():
            raise ValueError(f"{family} or a related source recording survived filtering.")
        return ids


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_npz(path: Path, fields):
    with np.load(path, allow_pickle=False) as src:
        if set(src.files) != set(fields):
            raise ValueError(f"Unexpected fields in {path}.")
        return {key: src[key] for key in fields}


def encode(raw, vocab) -> Windows:
    ids, dlc, gap = raw["can_id"], raw["dlc"], raw["gap_ms"]
    if ids.ndim != 2 or ids.shape[1] != WINDOW or dlc.shape != ids.shape or gap.shape != ids.shape:
        raise ValueError("Expected 128 frame IDs, DLCs and gaps per window.")
    if raw["data"].shape != (*ids.shape, MAX_DLC) or ((dlc < 0) | (dlc > MAX_DLC)).any():
        raise ValueError("Invalid payload or DLC shape.")
    found = np.searchsorted(vocab, ids).clip(max=len(vocab) - 1)
    mapped = np.where(vocab[found] == ids, found + 1, 0)
    payload = np.where(np.arange(MAX_DLC) < dlc[..., None], raw["data"], BYTE_PAD)
    known = np.isfinite(gap)
    elapsed = np.log1p(np.maximum(np.where(known, gap, 0), 0)) / 8
    return Windows(
        torch.as_tensor(mapped, dtype=torch.long),
        torch.as_tensor(payload, dtype=torch.long),
        torch.as_tensor(dlc, dtype=torch.long),
        torch.as_tensor(np.stack([elapsed, known], axis=-1), dtype=torch.float32),
    )


def load_public(
    group: str,
    path: Path | None,
    vocab,
    *,
    expected_count=NORMAL_COUNT + ATTACK_COUNT,
    teacher_sha256=TEACHER_SHA256,
):
    """Only the selected group's permitted target file is opened."""
    kind = GROUP_PACK_KIND[group]
    if kind is None:
        if path is not None:
            raise ValueError("A is local-only, so it cannot open a public pack.")
        return None, None, None
    if path is None:
        raise ValueError(f"{group} requires a {kind} public pack.")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["kind"] != kind or manifest["teacher_sha256"] != teacher_sha256:
        raise ValueError("Public pack kind or Teacher does not match the experiment.")
    raw = read_npz(path / "windows.npz", ("window_uid", *WINDOW_FIELDS))
    uids = raw["window_uid"]
    if len(uids) != expected_count or len(np.unique(uids)) != len(uids):
        raise ValueError("Invalid public window count or duplicate UIDs.")
    if "window_uids" in manifest:
        np.testing.assert_array_equal(uids, manifest["window_uids"])
    if "window_uid_sha256" in manifest and manifest["window_uid_sha256"] != uid_digest(uids):
        raise ValueError("The public UID order does not match its manifest digest.")
    target = GROUP_TARGET.get(group)
    values = None
    if target is not None:
        keys = {
            "teacher_scores": ("window_uid", "score_top5", "teacher_seen"),
            "labels": ("window_uid", "is_attack", "family", "recording_group"),
        }
        source = read_npz(path / f"{target}.npz", keys[target])
        np.testing.assert_array_equal(uids, source["window_uid"])
        values = source["score_top5" if target == "teacher_scores" else "is_attack"]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite target.")
        if target == "labels" and not np.isin(values, (0, 1)).all():
            raise ValueError("C requires binary labels.")
    return encode(raw, vocab), values, manifest
