"""Two counting tables as a stand-in for the FM Teacher (Student retest control). numpy only.

A window is one row of ``A`` (CAN IDs, [windows, frames]) and ``B`` (payload bytes,
[windows, frames, 8], with the padding as stored). The tables are counted on normal windows only:

- order table: how often each pair of consecutive IDs occurs. A window's score is the mean of the
  five largest ``-log((count + 1/nid) / (row + 1))``, where ``row`` counts the pairs that start
  with the previous ID and ``nid`` is the number of known IDs plus one.
- value table: every (ID, byte position, value) seen. A window's score is the number of frames
  with at least one byte value that was never seen for that ID at that position.

``both`` aligns each score on calibration half A (median -> 0, q99 -> 1, denominator at least 1)
and takes the larger one.

The ``message_*`` functions keep one score per frame instead (docs/steps/2.3-22-exam-revision.md,
section 4): the ``-log`` term of the pair that ends at the frame, and 0 or 1 for a byte value never
seen for that ID. They are aligned in the same way, on all frames of calibration half A. The first
frame of a window has no previous ID inside the window, so only the value table scores it.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ID_LIMIT = 4096  # a pair is coded as previous * 4096 + next
MAX_DLC = 8
TOP = 5
BATCH = 2048  # windows per batch, so that memory does not grow with the data
CAL_SEED = 2312  # same halves as canfl.student.fm_train.calibration_halves


@dataclass(frozen=True)
class Tables:
    pair_count: np.ndarray  # [4096 * 4096] int64
    seen: np.ndarray  # [4096, 8, 256] bool

    @property
    def row(self):
        return self.pair_count.reshape(ID_LIMIT, ID_LIMIT).sum(axis=1)

    @property
    def nid(self):
        return int(self.seen.any(axis=(1, 2)).sum()) + 1

    def summary(self):
        """The numbers used to check the tables against the registered ones."""
        return {
            "pairs": int(np.count_nonzero(self.pair_count)),
            "ids": self.nid - 1,
            "values": int(self.seen.sum()),
        }


@dataclass(frozen=True)
class Alignment:
    order_median: float
    order_q99: float
    value_median: float
    value_q99: float


def digest(ids):
    """Same as canfl.student.data.uid_digest (that module imports torch)."""
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def calibration_halves(n):
    order = np.random.default_rng(CAL_SEED).permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2 :])


def _checked(A, B=None):
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[1] < 2 or not np.issubdtype(A.dtype, np.integer):
        raise ValueError("IDs must be an integer array [windows, frames] with at least 2 frames.")
    if A.size and (A.min() < 0 or A.max() >= ID_LIMIT):
        raise ValueError(f"IDs must be in 0..{ID_LIMIT - 1}.")
    A = A.astype(np.int64)
    if B is None:
        return A
    B = np.asarray(B)
    if B.shape != (*A.shape, MAX_DLC) or not np.issubdtype(B.dtype, np.integer):
        raise ValueError("Payload must be an integer array [windows, frames, 8].")
    if B.size and (B.min() < 0 or B.max() > 255):
        raise ValueError("Payload bytes must be in 0..255.")
    return A, B.astype(np.int64)


def count(batches):
    """Count both tables from an iterable of (A, B) batches of normal windows."""
    pair_count = np.zeros(ID_LIMIT * ID_LIMIT, np.int64)
    seen = np.zeros((ID_LIMIT, MAX_DLC, 256), bool)
    position = np.arange(MAX_DLC)
    for A, B in batches:
        A, B = _checked(A, B)
        np.add.at(pair_count, (A[:, :-1] * ID_LIMIT + A[:, 1:]).ravel(), 1)
        seen[A[:, :, None], position, B] = True
    return Tables(pair_count, seen)


def _surprises(tables, A):
    """Batches of checked windows: (first window, ``-log`` term of every pair in the window)."""
    row, unseen_share = tables.row, 1 / tables.nid
    for first in range(0, len(A), BATCH):
        part = A[first : first + BATCH]
        previous = part[:, :-1]
        times = tables.pair_count[previous * ID_LIMIT + part[:, 1:]]
        yield first, -np.log((times + unseen_share) / (row[previous] + 1))


def _new_values(tables, A, B):
    """Batches of checked windows: (first window, whether a frame has an unseen byte value)."""
    position = np.arange(MAX_DLC)
    for first in range(0, len(A), BATCH):
        ids, payload = A[first : first + BATCH], B[first : first + BATCH]
        yield first, (~tables.seen[ids[:, :, None], position, payload]).any(axis=2)


def order_scores(tables, A):
    A = _checked(A)
    out = np.empty(len(A))
    for first, surprise in _surprises(tables, A):
        out[first : first + len(surprise)] = np.sort(surprise, 1)[:, -TOP:].mean(1)
    return out


def value_scores(tables, A, B):
    A, B = _checked(A, B)
    out = np.empty(len(A))
    for first, new in _new_values(tables, A, B):
        out[first : first + len(new)] = new.sum(axis=1)
    return out


def align(score, median, q99):
    return (np.asarray(score, np.float64) - median) / max(q99 - median, 1)


def calibrate(tables, A, B):
    """Alignment from normal calibration windows (pass half A only)."""
    order, value = order_scores(tables, A), value_scores(tables, A, B)
    return Alignment(
        float(np.median(order)),
        float(np.quantile(order, 0.99)),
        float(np.median(value)),
        float(np.quantile(value, 0.99)),
    )


def scores(tables, alignment, A, B):
    """The raw order and value scores and the combined score ``both`` of every window."""
    order, value = order_scores(tables, A), value_scores(tables, A, B)
    both = np.maximum(
        align(order, alignment.order_median, alignment.order_q99),
        align(value, alignment.value_median, alignment.value_q99),
    )
    return {"order": order, "value": value, "both": both}


def message_order_scores(tables, A):
    """[windows, frames - 1]: column j belongs to frame j + 1; the first frame has no score."""
    A = _checked(A)
    out = np.empty((len(A), A.shape[1] - 1))
    for first, surprise in _surprises(tables, A):
        out[first : first + len(surprise)] = surprise
    return out


def message_value_scores(tables, A, B):
    """[windows, frames]: 1 if any byte of the frame has a value never seen for its ID, else 0."""
    A, B = _checked(A, B)
    out = np.empty(A.shape)
    for first, new in _new_values(tables, A, B):
        out[first : first + len(new)] = new
    return out


def calibrate_messages(tables, A, B):
    """Alignment of the per-message scores from normal calibration windows (pass half A only)."""
    order, value = message_order_scores(tables, A), message_value_scores(tables, A, B)
    return Alignment(
        float(np.quantile(order, 0.5)),
        float(np.quantile(order, 0.99)),
        float(np.quantile(value, 0.5)),
        float(np.quantile(value, 0.99)),
    )


def message_scores(tables, alignment, A, B):
    """The combined score of every frame, float32 [windows, frames].

    ``alignment`` comes from ``calibrate_messages``. Raises ValueError if the scores cannot be a
    distillation target: NaN, infinite, or all the same.
    """
    out = align(message_value_scores(tables, A, B), alignment.value_median, alignment.value_q99)
    order = align(message_order_scores(tables, A), alignment.order_median, alignment.order_q99)
    out[:, 1:] = np.maximum(out[:, 1:], order)
    out = out.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Per-message table scores must be finite.")
    if not out.size or out.min() == out.max():
        raise ValueError("Per-message table scores are all the same.")
    return out


def save(path, tables, alignment, meta):
    """Write the tables (sparse), the alignment and the metadata to one npz; never overwrite."""
    pairs = np.flatnonzero(tables.pair_count)
    ids, positions, values = np.nonzero(tables.seen)
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream,
            pairs=pairs,
            pair_count=tables.pair_count[pairs],
            value_id=ids.astype(np.int16),
            value_position=positions.astype(np.int8),
            value_byte=values.astype(np.int16),
            alignment=np.array(
                [
                    alignment.order_median,
                    alignment.order_q99,
                    alignment.value_median,
                    alignment.value_q99,
                ]
            ),
            meta=np.array(json.dumps(meta)),
        )


def load(path):
    """Read what ``save`` wrote: (tables, alignment, meta)."""
    with np.load(path, allow_pickle=False) as z:
        pair_count = np.zeros(ID_LIMIT * ID_LIMIT, np.int64)
        pair_count[z["pairs"]] = z["pair_count"]
        seen = np.zeros((ID_LIMIT, MAX_DLC, 256), bool)
        seen[z["value_id"], z["value_position"], z["value_byte"]] = True
        alignment = Alignment(*(float(v) for v in z["alignment"]))
        meta = json.loads(str(z["meta"]))
    return Tables(pair_count, seen), alignment, meta
