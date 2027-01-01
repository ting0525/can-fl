"""The car's program: heartbeat, newest model, training, upload.

docs/interfaces.md, section 5, "車端代理的規則". Every decision looks at the newest state only, so
a car that was offline has caught up after one heartbeat. Three things go on side by side:

- the heartbeat thread, so that a slow download never looks like a lost connection;
- ``react``: new model, new pack, start or stop training;
- the work thread: training for one round and the upload of its result.
"""

import threading
import time
from dataclasses import dataclass, field

from canfl.types import TrainConfig, from_npz, sha256, to_npz


@dataclass
class Work:
    """Training for one round, and the upload of its result."""

    round: int
    stop: threading.Event = field(default_factory=threading.Event)
    busy: bool = True
    thread: threading.Thread | None = None


class Agent:
    def __init__(
        self,
        car: str,
        run: str,
        transport,
        trainer,
        log,
        *,
        reserve_s: float = 5.0,  # kept free for the upload when slow cars do less
        patience_s: float | None = None,  # stop after so long without the server
        farewell_s: float = 120.0,  # at the end: as long as the server waits for the last word
        background: bool = True,
        on_model=None,  # called with (version, weights, has it learned the Teacher's scores?)
        clock=time.monotonic,
        sleep=time.sleep,
    ):
        self.car, self.run_name = car, run
        self.transport, self.trainer, self.log = transport, trainer, log
        self.reserve_s, self.patience_s, self.farewell_s = reserve_s, patience_s, farewell_s
        self.background, self.on_model = background, on_model
        self.clock, self.sleep = clock, sleep
        self.state: dict | None = None
        self.version = self.weights = self.pack_id = None
        self.trained_round = -1
        self.work: Work | None = None
        self.offline_since = None
        self.failure: BaseException | None = None
        self.heartbeat_s = 2.0
        self._over = threading.Event()

    def run(self):
        thread = threading.Thread(target=self._keep_beating, daemon=True)
        thread.start()
        try:
            while self.react():
                self.sleep(min(0.5, self.heartbeat_s / 2))
        finally:
            self._over.set()
        thread.join()
        self._raise_failure()

    def step(self) -> bool:
        """One heartbeat and what follows from it. False: the experiment is over."""
        self.beat()
        return self.react()

    # ---- heartbeat ----

    def _keep_beating(self):
        try:
            while not self._over.is_set():
                self.beat()
                self._over.wait(self.heartbeat_s)
        except BaseException as error:
            self.failure = error

    def _message(self):
        who = {"car": self.car, "run": self.run_name, "seed": self.trainer.seed}
        return who | {"in_use_version": self.version}

    def beat(self):
        sent = self.clock()
        try:
            state = self.transport.heartbeat(self._message())
        except ConnectionError:
            if self.offline_since is None:
                self.offline_since = sent
            waited = self.clock() - self.offline_since
            if self.patience_s is not None and waited > self.patience_s:
                raise SystemExit(f"{self.car}: no server for {waited:.0f} s") from None
            return
        if "round" not in state:
            raise SystemExit(f"{self.car}, {self.run_name}: the server says {state}")
        if self.offline_since is not None:
            self.log("reconnect", offline_s=self.clock() - self.offline_since)
            self.offline_since = None
        self.heartbeat_s = state["heartbeat_s"]
        left = state["seconds_left"]  # counted from before the call: rather too short than too long
        ends = None if left is None else sent + left
        self.state = state | {"ends": ends}

    # ---- what follows ----

    def _raise_failure(self):
        if isinstance(self.failure, SystemExit):
            raise self.failure
        if self.failure is not None:
            raise RuntimeError(f"{self.car}: a background thread failed.") from self.failure

    def react(self) -> bool:
        """False: the experiment is over and the server knows that this car has the last model."""
        self._raise_failure()
        state = self.state
        if state is None:
            return True
        busy = self.work is not None and self.work.busy
        if busy and state["check_version"] and self.work.round != state["round"]:
            self.work.stop.set()  # before any download: nobody needs this round any more
        if self._is_over(state):
            return True
        try:
            if state["version"] != self.version:
                self._switch(state["model"])
            if state["pack"] is not None and state["pack"]["id"] != self.pack_id and not busy:
                self._use_pack(state["pack"])
        except ConnectionError:
            return True  # again after the next heartbeat
        if state is not self.state or self._is_over(state):
            return True  # the download took long: look at newer news, or wait for it
        if state["status"] == "finished":
            self._end()
            return False
        if state["status"] == "running":
            self._train(state)
        return True

    def _is_over(self, state) -> bool:
        """The news is about a round that has ended since, and there is no newer news: the line may
        be cut. Then nothing new begins, neither a download nor training."""
        return state["ends"] is not None and self.clock() >= state["ends"]

    def _end(self):
        """No thread is left behind, its error is not lost, and the server is told."""
        if self.work is not None:
            self.work.stop.set()
            if self.work.thread is not None:
                self.work.thread.join(90)  # the server answers every upload once it is over
                if self.work.thread.is_alive():
                    raise RuntimeError(f"{self.car}: the last upload does not end.")
        self._raise_failure()
        self.log("end", version=self.version)
        start = self.clock()
        while self.clock() - start <= self.farewell_s:
            try:
                self.transport.heartbeat(self._message() | {"done": True})
                return
            except ConnectionError:
                self.sleep(self.heartbeat_s)

    # ---- model and pack ----

    def _fetch(self, item):
        content = self.transport.download(item["url"])
        if sha256(content) != item["sha256"]:
            raise ConnectionError(f"{item['url']} arrived damaged")
        return content

    def _switch(self, model):
        start = self.clock()
        content = self._fetch(model)
        loaded = self.clock()
        weights, _ = from_npz(content)
        self.log(
            "model_switch",
            from_version=self.version,
            to_version=model["version"],
            download_s=loaded - start,
            load_s=self.clock() - loaded,
        )
        self.version, self.weights = model["version"], weights
        if self.on_model is not None:  # before the next training, on the same cores
            self.on_model(model["version"], weights, model["scores"])

    def _use_pack(self, pack):
        start = self.clock()
        content = self._fetch(pack)
        loaded = self.clock()
        self.trainer.use_pack(content)
        self.pack_id = pack["id"]
        times = {"download_s": loaded - start, "load_s": self.clock() - loaded}
        self.log("pack", id=pack["id"], bytes=len(content), **times)

    # ---- training ----

    def _train(self, state):
        if self.work is not None and self.work.busy:
            return  # it ends within one step, or (no version check) an old round is finished too
        if state["round"] <= self.trained_round:
            return
        config, limit = TrainConfig(**state["train"]), None
        if state["adaptive_work"]:
            limit = state["ends"] - self.reserve_s - self.clock()
            if limit <= self.trainer.step_s(config):
                return  # not even one step would be in time
        self.trained_round = state["round"]
        self.work = Work(state["round"])
        args = (self.work, self.version, self.weights, config, limit)
        if self.background:
            self.work.thread = threading.Thread(target=self._guard, args=args, daemon=True)
            self.work.thread.start()
        else:
            self._do(*args)

    def _guard(self, work, *args):
        try:
            self._do(work, *args)
        except BaseException as error:  # shown by the next react(), not lost in the thread
            self.failure, work.busy = error, False

    def _do(self, work, version, weights, config, limit):
        start = self.clock()
        result = self.trainer.train(weights, work.round, config, work.stop.is_set, limit)
        fields = {"round": work.round, "base_version": version}
        if result is None:
            self.log("train_done", **fields, abandoned=True, train_s=self.clock() - start)
        else:
            kept = ("n_held", "n_trained", "done", "train_s", "loss")
            fields |= {k: getattr(result, k) for k in kept}
            self.log("train_done", **fields, abandoned=False)
            who = {"car": self.car, "run": self.run_name, "seed": self.trainer.seed}
            self._upload(work, to_npz(result.weights, who | fields))
        work.busy = False

    def _upload(self, work, content):
        """Try until the server answers, or until nobody needs this round any more. The server
        counts an update once, however often it arrives."""
        while not work.stop.is_set():
            start = self.clock()
            try:
                answer = self.transport.upload(content)
            except ConnectionError:
                work.stop.wait(self.heartbeat_s)
                continue
            self.log("upload", round=work.round, upload_s=self.clock() - start, **answer)
            if answer["reason"] in ("invalid", "unknown_car"):  # the round would wait for ever
                raise RuntimeError(f"{self.car}: the server cannot use the update: {answer}")
            return
        self.log("upload_given_up", round=work.round)
