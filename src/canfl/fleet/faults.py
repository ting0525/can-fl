"""Which car is offline or late in which round, and which cars are slow (module 5.3).

The plan is drawn once from a seed, before the experiment, and every group of the experiment uses
the same plan. It is written in rounds, not in seconds (plan of 2027-01-01): the groups need a
different time for a round, and they should still lose the same cars in the same rounds.

``canfl.fl.faulty`` injects ``offline`` and ``late``. ``slow`` only names the cars that get less
CPU during the whole run: whoever starts the cars (the limits in K8s) has to read it from the plan.
"""

import numpy as np

OFFLINE, LATE, SLOW = 0.30, 0.20, 2  # share of the rounds, share of the rest, number of cars


def plan(cars, rounds: int, seed: int, offline=OFFLINE, late=LATE, slow=SLOW) -> dict:
    """{"offline": {car: [rounds]}, "late": {car: [rounds]}, "slow": [cars], ...}

    A car is never offline and late in the same round.
    """
    draw = np.random.default_rng([seed, 53]).random((rounds, len(cars), 2))
    gone = draw[..., 0] < offline
    behind = ~gone & (draw[..., 1] < late)
    chosen = np.random.default_rng([seed, 54]).permutation(len(cars))[:slow]

    def rounds_of(table):
        return {car: np.flatnonzero(table[:, i]).tolist() for i, car in enumerate(cars)}

    return {
        "seed": seed,
        "rounds": rounds,
        "share_offline": offline,
        "share_late": late,
        "offline": rounds_of(gone),
        "late": rounds_of(behind),
        "slow": [cars[i] for i in sorted(chosen)],
    }
