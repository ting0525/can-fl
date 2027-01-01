"""Types and the file format shared by the server and the cars (docs/interfaces.md, section 0).

Weights travel as one npz: the arrays of the Student's ``state_dict`` plus ``meta``, a JSON string.
"""

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Weights = dict[str, np.ndarray]  # names of the Student's state_dict -> arrays
META = "meta"
MAX_BYTES, MAX_ARRAYS = 64 * 2**20, 300  # of a file from a car, after unpacking


@dataclass(frozen=True)
class TrainConfig:
    """Local work of one round, told by the server and the same for every car."""

    share: float = 0.30  # part of the car's own windows in one round
    scores: bool = False  # this round also learns the Teacher's scores of the knowledge pack
    first_round: int = 0  # the run goes on from a model that has this many rounds behind it


@dataclass
class TrainResult:
    weights: Weights
    n_held: int  # the car's own windows: the weight in the average (D25)
    n_trained: int  # windows really used in this round
    done: float  # 1.0 = the whole round; 0.4 = the car stopped after 40 % of its steps
    train_s: float
    loss: dict[str, float]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_checked(folder: Path, name: str, files: dict[str, str]) -> bytes:
    """A file of the fleet, exactly as it was exported (``files``: name -> sha256)."""
    content = (Path(folder) / name).read_bytes()
    if sha256(content) != files[name]:
        raise ValueError(f"{Path(folder) / name} is not the exported file.")
    return content


def to_npz(weights: Weights, meta: dict) -> bytes:
    """Same arrays and meta -> same bytes, whatever the order, so a version has one checksum."""
    if META in weights:
        raise ValueError("A weight may not be called 'meta'.")
    out = io.BytesIO()
    arrays = {k: weights[k] for k in sorted(weights)}
    np.savez(out, **arrays, **{META: np.array(json.dumps(meta, sort_keys=True))})
    return out.getvalue()


def from_npz(data: bytes, max_bytes: int | None = None) -> tuple[Weights, dict]:
    """``max_bytes``: refuse a file that unpacks to more than this, before unpacking it."""
    if max_bytes is not None:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = z.infolist()
        if len(files) > MAX_ARRAYS or sum(f.file_size for f in files) > max_bytes:
            raise ValueError("The file is too large.")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        weights = {k: z[k] for k in z.files if k != META}
        return weights, json.loads(str(z[META]))
