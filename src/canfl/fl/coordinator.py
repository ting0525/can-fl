"""The server's rules: rounds, deadline, who is online, which updates count.

docs/interfaces.md, section 5. No network and no threads in here: the HTTP server (or a test)
calls ``heartbeat``, ``upload`` and ``tick``. Commands are a *state*, not events, so a car that was
offline reads the state once and has caught up.

When anything fails in here (a full disk), the run is broken: the error goes to the caller, and
every later call fails too. Nothing is averaged from a half-written state.
"""

import functools
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

from canfl.fl.aggregate import aggregate
from canfl.fl.store import Store
from canfl.types import MAX_BYTES, TrainConfig, Weights, from_npz

WAITING, RUNNING, FINISHED = "waiting", "running", "finished"
OK, STALE, DUPLICATE, INVALID = "ok", "stale", "duplicate", "invalid"
UNKNOWN = "unknown_car"  # not a car of this run: another name, run or seed


@dataclass(frozen=True)
class RunConfig:
    run: str
    cars: tuple[str, ...]  # also the order of the sum in the average
    rounds: int = 60
    scores_from: int = 50  # first round (counted from 0) that also learns the knowledge pack
    first_round: int = 0  # go on from the model of an earlier run, which did that many rounds
    share: float = 0.30
    deadline_s: float | None = None  # None: wait for every car (reference)
    deadline_scores_s: float | None = None  # rounds with the pack take about twice the time
    wait_deadline: bool = False  # never close a round early, even when every online car is in
    check_version: bool = False  # refuse updates of an older round
    adaptive_work: bool = False  # slow cars do fewer steps, to be in time
    heartbeat_s: float = 2.0
    max_time_s: float | None = None
    seed: int = 0

    def __post_init__(self):
        if not self.cars or len(set(self.cars)) != len(self.cars):
            raise ValueError("The cars must have different names.")
        limits = [x for x in (self.deadline_s, self.deadline_scores_s) if x is not None]
        if self.rounds <= self.first_round or any(x <= 0 for x in limits):
            raise ValueError("A run needs at least one round and a positive deadline.")
        if not 0 <= self.first_round <= self.scores_from:
            raise ValueError("A later start has to be before the knowledge pack is used.")
        needs_it = (limits, self.wait_deadline, self.check_version, self.adaptive_work)
        if self.deadline_s is None and any(needs_it):
            raise ValueError("Waiting for every car has no deadline, no check and no limit.")


def whole_or_broken(method):
    """Hold the lock; after an unexpected error refuse everything that follows."""

    @functools.wraps(method)
    def guarded(self, *args):
        with self.lock:
            if self.broken is not None:
                raise RuntimeError("The run is broken.") from self.broken
            try:
                return method(self, *args)
            except Exception as error:
                self.broken = error
                raise

    return guarded


@dataclass(frozen=True)
class Update:
    """What a car sent, unpacked."""

    content: bytes
    weights: Weights
    meta: dict

    @property
    def key(self):
        return self.meta.get("car"), self.meta.get("round")


class Coordinator:
    def __init__(
        self,
        config: RunConfig,
        store: Store,
        initial: Weights,
        pack=None,
        held=None,
        clock=None,
        source=None,
    ):
        """``pack``: {"id", "url", "sha256"} of the knowledge pack, or None (no distillation).
        ``held``: {car: its number of windows}; an update with another number is refused.
        ``source``: where the windows came from, only written down."""
        self.config, self.store, self.pack, self.held = config, store, pack, held
        self.clock = clock or time.time
        self.status, self.round, self.version = WAITING, config.first_round, config.first_round
        self.shapes = {k: (v.shape, v.dtype) for k, v in initial.items()}
        self.model = store.save_model(self.version, initial) | {"scores": False}
        self.started = self.round_end = None
        self.versions: dict[int, int] = {}  # round -> the version it started from
        self.seen: dict[str, float] = {}  # car -> last heartbeat
        self.online: set[str] = set()
        self.updates: dict[tuple[str, int], tuple[Weights, int]] = {}  # of this round
        self.taken: set[tuple[str, int]] = set()  # (car, its round) of the whole run
        self.told: set[str] = set()  # cars that have the last model and have said so
        self.lock = threading.RLock()
        self.broken: Exception | None = None
        store.save_config(asdict(config) | {"pack": pack, "held": held} | (source or {}))
        store.log("run_start", run=config.run, config=asdict(config), pack=pack, held=held)

    # ---- called by the cars ----

    @whole_or_broken
    def heartbeat(self, msg: dict) -> dict:
        car = msg.get("car")
        if not self._is_mine(msg):
            return {"status": UNKNOWN, "run": self.config.run}
        self.seen[car] = self.clock()
        if car not in self.online:
            self.online.add(car)
            self.store.log("car_online", car=car, round=self.round)
        self.tick()
        if self.status == FINISHED and msg.get("done") is True:
            self.told.add(car)
        return self.state()

    @whole_or_broken
    def peek(self) -> dict:
        """The state for a monitor. Unlike a heartbeat it says nothing about a car."""
        self.tick()
        return self.state()

    def fail(self, error: Exception):
        """Something around the coordinator failed (a file cannot be read): the run is over."""
        with self.lock:
            self.broken = self.broken or error

    def upload(self, data: bytes) -> dict:
        update = self.unpack(data)  # outside the lock: the other cars need not wait for it
        with self.lock:
            self.tick()
            return self.take(update)

    @staticmethod
    def unpack(data: bytes) -> Update | None:
        try:
            weights, meta = from_npz(data, MAX_BYTES)
        except Exception:  # whatever a broken file does
            return None
        named = isinstance(meta, dict) and isinstance(meta.get("car"), str)
        return Update(data, weights, meta) if named and type(meta.get("round")) is int else None

    @whole_or_broken
    def take(self, update: Update | None) -> dict:
        """Judge an update in the round that ``tick`` has found just before, under the same lock."""
        if update is None:
            self.store.log("update", round=self.round, accepted=False, reason=INVALID)
            return {"accepted": False, "reason": INVALID}
        reason = self._judge(update)
        (car, base), held = update.key, update.meta.get("n_held")
        if reason == OK:
            self.store.save_update(self.round, car, base, update.content)
            self.updates[update.key] = (update.weights, held)
            self.taken.add(update.key)
        kept = {k: update.meta.get(k) for k in ("n_trained", "done", "train_s", "loss")}
        self.store.log(
            "update",
            car=car,
            round=self.round,
            base_round=base,
            base_version=update.meta.get("base_version"),
            accepted=reason == OK,
            reason=reason,
            n_held=held,
            bytes=len(update.content),
            **kept,
        )
        if reason == OK:
            self.tick()
        return {"accepted": reason == OK, "reason": reason}

    @whole_or_broken
    def alert(self, msg: dict) -> dict:
        self.store.log("alert", **{k: v for k, v in msg.items() if k not in ("t", "event")})
        return {"ok": True}

    def _is_mine(self, msg):
        config, seed = self.config, msg.get("seed")
        same = type(seed) is int and (msg.get("run"), seed) == (config.run, config.seed)
        return same and msg.get("car") in config.cars

    def _judge(self, update):
        meta, weights = update.meta, update.weights
        if not self._is_mine(meta):
            return UNKNOWN
        if self.status == FINISHED:
            return FINISHED
        car, base = update.key
        held = meta.get("n_held")
        if base not in self.versions:
            return INVALID  # also everything that comes before the start
        if type(held) is not int or held <= 0 or (self.held and held != self.held[car]):
            return INVALID
        version = meta.get("base_version")
        if type(version) is not int or version != self.versions[base]:
            return INVALID
        if {k: (v.shape, v.dtype) for k, v in weights.items()} != self.shapes:
            return INVALID
        if not all(np.isfinite(v).all() for v in weights.values()):
            return INVALID  # one broken car must not break the model of everybody
        if (car, base) in self.taken:
            return DUPLICATE  # sent again because our answer was lost; maybe rounds ago
        if self.config.check_version and base != self.round:
            return STALE
        return OK

    # ---- time ----

    @whole_or_broken
    def tick(self):
        """Look at the clock: who went offline, and is the round over?"""
        now, config = self.clock(), self.config
        for car in sorted(self.online):
            if now - self.seen[car] > 3 * config.heartbeat_s:
                self.online.discard(car)
                self.store.log("car_offline", car=car, round=self.round)
        if self.status == WAITING and self.online == set(config.cars):
            self.status, self.started = RUNNING, now
            self._open()
        while self.status == RUNNING:
            out_of_time = self.run_end is not None and now >= self.run_end
            over = self._round_over(now) or (out_of_time and config.deadline_s is not None)
            if over:  # at the end of the run too: what has arrived in time counts
                self._average()
                self.round += 1
            if self.round >= config.rounds:
                self._finish("rounds")
            elif out_of_time:
                self._finish("max_time")
            elif over:
                self._open()
            else:
                break

    @property
    def run_end(self):
        limit = self.config.max_time_s
        return None if limit is None or self.started is None else self.started + limit

    def _round_over(self, now):
        fresh = {car for car, base in self.updates if base == self.round}
        if self.config.deadline_s is None:
            return fresh == set(self.config.cars)
        all_in = not self.config.wait_deadline and bool(self.online) and self.online <= fresh
        return now >= self.round_end or all_in

    def _open(self):
        limit = self.config.deadline_s
        if self._scores() and self.config.deadline_scores_s is not None:
            limit = self.config.deadline_scores_s
        self.round_end = None if limit is None else self.clock() + limit
        self.updates = {}
        self.versions[self.round] = self.version
        self.store.log(
            "round_start", round=self.round, version=self.version, deadline=self.round_end
        )

    def _average(self):
        place = {car: i for i, car in enumerate(self.config.cars)}
        used = sorted(self.updates, key=lambda key: (place[key[0]], key[1]))  # not by arrival
        if used:
            merged = aggregate([self.updates[key] for key in used])
            saved = self.store.save_model(self.version + 1, merged)
            # the detector may use the second score only if every part of the average learned it
            learned = self.pack is not None and all(r >= self.config.scores_from for _, r in used)
            self.model = saved | {"scores": learned}
            self.version += 1
        self.updates = {}
        self.store.log(
            "aggregate",
            round=self.round,
            new_version=self.version if used else None,
            cars=[car for car, _ in used],
            base_rounds=[base for _, base in used],
        )

    def _finish(self, reason):
        self.status, self.updates, self.round_end = FINISHED, {}, None
        self.store.log("run_end", reason=reason, rounds=self.round)

    def _scores(self):
        """Does this round also learn the Teacher's scores of the pack?"""
        return self.pack is not None and self.round >= self.config.scores_from

    def state(self) -> dict:
        config = self.config
        ends = [x for x in (self.round_end, self.run_end) if x is not None]
        left = max(0.0, min(ends) - self.clock()) if ends else None
        return {
            "run": config.run,
            "status": self.status,
            "round": self.round,
            "version": self.version,
            "seconds_left": left if self.status == RUNNING else None,
            "model": self.model,
            "pack": self.pack,
            "train": asdict(TrainConfig(config.share, self._scores(), config.first_round)),
            "check_version": config.check_version,
            "adaptive_work": config.adaptive_work,
            "heartbeat_s": config.heartbeat_s,
        }
