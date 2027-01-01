"""The same server behind a bad network, with the faults of a plan (module 5.3).

The faults are injected where the calls reach the server, under the coordinator's lock: a fault and
the round it belongs to cannot slip apart. A car only sees that its call failed or took long; its
program does not know that faults are injected.

- offline: while the server is in this round, every heartbeat and every upload of the car fails.
  If the plan says ``"cut": "upload"`` (4.4-3), the first round of every stretch is different: the
  car still gets the model and trains, and its first upload of this round cuts the line.
- late: the car's update *for this round* arrives only after the round was closed. Heartbeats work.
"""

import time

from canfl.fl.coordinator import RUNNING
from canfl.fleet.faults import by_upload, first_rounds


class FaultyCoordinator:
    def __init__(self, inner, plan: dict, *, poll_s=0.2, sleep=time.sleep):
        if set(plan["offline"]) != set(inner.config.cars) or plan["rounds"] < inner.config.rounds:
            raise ValueError("The plan was made for other cars or for fewer rounds.")
        self.inner, self.poll_s, self.sleep = inner, poll_s, sleep
        self.offline = {car: set(rounds) for car, rounds in plan["offline"].items()}
        self.late = {car: set(rounds) for car, rounds in plan["late"].items()}
        self._uncut = set()  # (car, round): still connected, its first upload will cut the line
        if "cut" in plan:
            gone = by_upload(plan)["offline"]
            self._uncut = {(car, r) for car in gone for r in first_rounds(gone[car])}
        self._logged = set()
        inner.store.log("fault_plan", **plan)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _once(self, kind, car, round_, **more):
        """One line in the event log for every injected fault, however often the car tries."""
        if (kind, car, round_) not in self._logged:
            self._logged.add((kind, car, round_))
            self.inner.store.log("fault", kind=kind, car=car, round=round_, **more)

    def _reach(self, car, sends=None):
        """Call it with the lock held, after ``tick``, and do not look at the clock again.
        ``sends``: the round of the update that the car is sending."""
        inner = self.inner
        if inner.status != RUNNING or inner.round not in self.offline.get(car, ()):
            return
        here, at = (car, inner.round), "round"
        if here in self._uncut:
            if sends != inner.round:
                return
            self._uncut.remove(here)  # gone from now on, this update included
            at = "upload"
        self._once("offline", car, inner.round, at=at)
        raise ConnectionError("offline (injected)")

    def heartbeat(self, msg):
        with self.inner.lock:
            self.inner.tick()
            self._reach(msg.get("car"))
            state = self.inner.heartbeat(msg)
            self._reach(msg.get("car"))  # it looked at the clock: the next round may have begun
            return state

    def upload(self, data):
        inner, update, start = self.inner, self.inner.unpack(data), self.inner.clock()
        car, base = (None, None) if update is None else update.key
        held = False
        while True:
            with inner.lock:
                inner.tick()
                now = inner.round if inner.status == RUNNING else None
                if base is None or now != base or base not in self.late.get(car, ()):
                    if held:
                        self._once("late", car, base, held_s=inner.clock() - start)
                    self._reach(car, base)
                    return inner.take(update)
                self._reach(car)
            held = True
            self.sleep(self.poll_s)
