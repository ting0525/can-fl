"""FedAvg on numpy arrays (docs/interfaces.md, section 4)."""

import numpy as np

from canfl.types import Weights


def aggregate(updates: list[tuple[Weights, int]]) -> Weights:
    """Average every array, weighted by the windows each car holds (D25).

    Bit for bit the same as the single-machine simulation (``canfl.student.fm_fl.average``) when
    the updates come in the same order, so the two can be compared exactly.
    """
    if not updates:
        raise ValueError("There is nothing to average.")
    first = updates[0][0]
    for weights, held in updates:
        if held <= 0:
            raise ValueError("A car must hold at least one window.")
        if set(weights) != set(first) or any(weights[k].shape != first[k].shape for k in first):
            raise ValueError("The updates do not have the same arrays.")
    total = float(sum(held for _, held in updates))
    out = {}
    for key, value in first.items():
        if np.issubdtype(value.dtype, np.floating):
            out[key] = sum(w[key] * (held / total) for w, held in updates)
        else:
            out[key] = value.copy()
    return out
