"""Which car is offline or late in which round, and which cars are slow (module 5.3).

The plan is drawn once from a seed, before the experiment, and every group of the experiment uses
the same plan. It is written in rounds, not in seconds (plan of 2027-01-01): the groups need a
different time for a round, and they should still lose the same cars in the same rounds.

``canfl.fl.faulty`` injects ``offline`` and ``late``. ``slow`` only names the cars that get less
CPU during the whole run: whoever starts the cars (the limits in K8s) has to read it from the plan.

There are two kinds. ``plan``: every round on its own. ``stretches``: every car is away for the
same number of rounds, in a few stretches, and its line is cut by its first upload of a stretch
(``"cut": "upload"``, 4.4-3). Only the second kind can be repeated bit for bit by the single-machine
simulation, because what a car trains then follows from the plan alone. Rounds count from 0.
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


def stretches(cars, rounds: int, seed: int, away=18, parts=4) -> dict:
    """Every car is offline in exactly ``away`` rounds, in ``parts`` stretches, each car on its own.

    A stretch has at least one round, there is at least one online round between two stretches, and
    every car is online in the first round. The lengths and the places are drawn separately, each
    uniformly among all that fit.
    """
    if not 0 < parts <= away or rounds - away < parts:
        raise ValueError("So many stretches do not fit.")
    rng, offline = np.random.default_rng([seed, 55]), {}
    for car in cars:
        cuts = np.sort(rng.choice(away - 1, parts - 1, replace=False)) + 1
        lengths = np.diff([0, *cuts, away])
        before = np.sort(rng.choice(rounds - away, parts, replace=False)) + 1  # online so far
        starts = before + np.cumsum([0, *lengths[:-1]])
        gone = [np.arange(s, s + n) for s, n in zip(starts, lengths, strict=True)]
        offline[car] = np.concatenate(gone).tolist()
    return {
        "seed": seed,
        "rounds": rounds,
        "cut": "upload",
        "away": away,
        "stretches": parts,
        "offline": offline,
        "late": {car: [] for car in cars},
        "slow": [],
    }


def first_rounds(gone) -> set[int]:
    """The first round of every stretch."""
    return {r for r in gone if r - 1 not in gone}


def by_upload(plan: dict) -> dict:
    """The plan, if what a car trains follows from it alone; an error if not."""
    if plan.get("cut") != "upload" or any(plan["late"].values()) or plan["slow"]:
        raise ValueError("Only a plan that cuts the line at the upload can be simulated.")
    return plan


def work(plan: dict) -> dict[str, tuple[set[int], set[int]]]:
    """{car: (lost, away)}. ``lost``: the car trains the whole round, but the line is cut when it
    sends the update. ``away``: it has no connection and does nothing."""
    out = {}
    for car, gone in by_upload(plan)["offline"].items():
        lost = first_rounds(gone)
        out[car] = (lost, set(gone) - lost)
    return out


def arrived(plan: dict) -> list[list[str]]:
    """The cars whose update counts, round by round."""
    offline = by_upload(plan)["offline"]
    return [[car for car, gone in offline.items() if r not in gone] for r in range(plan["rounds"])]


def learned_in(plan: dict, scores_from: int) -> int:
    """The first round whose average has learned the Teacher's scores (``rounds``: none has).
    It is later than ``scores_from`` when every car is offline in that round."""
    came = arrived(plan)
    return next((r for r in range(scores_from, plan["rounds"]) if came[r]), plan["rounds"])


def in_use(plan: dict) -> dict[str, list[int]]:
    """{car: for every round, in which round it got the model that its detector uses}.

    An offline car goes on with the model it got at the start of the stretch.
    """
    out = {}
    for car, (_, away) in work(plan).items():
        got = []
        for r in range(plan["rounds"]):
            got.append(got[-1] if r in away else r)
        out[car] = got
    return out
