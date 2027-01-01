"""The car's detector: a window of 128 messages is judged as soon as it is complete (module 4.3b).

    python -m canfl.car.detector run --config detector.yaml
    python -m canfl.car.detector prepare --data <car's folder> --weights v060.npz \\
        --models <new folder>

Two programs run on a car, on different cores. ``canfl.car`` trains. For every new global model it
scores the car's own calibration windows and hands over one file with the weights, the alignment
and the threshold (``Calibrator``), so a model is never used with the threshold of another one.
This program takes the newest file between two windows. ``prepare`` writes such a file without
training, for the runs that only detect.

There is no bus: the car's own recordings are replayed by the clock (``Stream``). The last message
of every window has a fixed time, whatever this program is doing, and the delay counts from there.
A window that has waited longer than ``max_wait_s`` is lost, the oldest first. Nothing is written
before the end, because a slow SD card would look like a slow detector.
"""

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from canfl.events import EventLog, usage
from canfl.student import data, fm_train, gates
from canfl.student.model import SCORE_GROUPS, WINDOW, Windows
from canfl.types import from_npz, read_checked, to_npz

LOW, HIGH = 0.5, 0.99  # the two quantiles of ``gates.quantile_align``
NEXT_S = 0.01  # recordings further apart than this are not one drive


def car_info(folder) -> dict:
    return json.loads((Path(folder) / "car.json").read_text(encoding="utf-8"))


def student(info):
    width, layers = info["size"]
    return fm_train.FMStudent(len(info["id_vocab"]), width=width, layers=layers, dense=True).eval()


def load(model, weights):
    model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})


def top5_at_once(model, x: Windows) -> torch.Tensor:
    """``Student.top5_nll`` of one window: the eight mask groups in one batch instead of one after
    the other. The same number, about a third faster on one core."""
    groups = torch.arange(WINDOW) % SCORE_GROUPS
    masks = torch.arange(SCORE_GROUPS)[:, None] == groups
    eight = Windows(*(v.expand(SCORE_GROUPS, *v.shape[1:]) for v in x))
    return model.masked_nll(eight, masks).topk(5).values.mean()


# ---- from the trainer to the detector ----


class Calibrator:
    """Called with every new global model: one file with everything that the detector needs."""

    def __init__(self, folder: Path, models: Path, log=None):
        info = car_info(folder)
        read_checked(folder, "calibration.npz", info["files"])
        keys = ("window_uid", *data.WINDOW_FIELDS, "half")
        raw = data.read_npz(Path(folder) / "calibration.npz", keys)
        windows = data.encode(raw, np.asarray(info["id_vocab"]))
        self.halves = [Windows(*(x[raw["half"] == h] for x in windows)) for h in "AB"]
        self.model, self.models, self.log = student(info), Path(models), log
        self.models.mkdir(parents=True)  # a new folder: no model of an older run is lying in it

    def __call__(self, version: int, weights, scores: bool) -> Path:
        """``scores``: this model has learned the Teacher's scores, so its score head counts."""
        start = time.monotonic()
        load(self.model, weights)
        cpu = torch.device("cpu")
        a, b = (fm_train.score_windows(self.model, x, cpu, scores, batch=32) for x in self.halves)
        wide = {k: v.astype(np.float64) for k, v in a.items()}  # as ``gates`` does it
        meta = {
            "version": version,
            "edges": {k: [float(np.quantile(v, q)) for q in (LOW, HIGH)] for k, v in wide.items()},
            "threshold": gates.q99(gates.fuse(a, b)),
        }
        path = self.models / f"v{version:03d}.npz"
        part = path.with_suffix(".part")
        part.write_bytes(to_npz(weights, meta))
        os.replace(part, path)  # the detector never sees half a file
        if self.log is not None:
            spent = time.monotonic() - start
            self.log("calibrated", version=version, seconds=spent, threshold=meta["threshold"])
        return path


class Judge:
    """The newest model with its own alignment and threshold."""

    def __init__(self, info, models: Path, clock=time.monotonic):
        self.vocab, self.model = np.asarray(info["id_vocab"]), student(info)
        self.models, self.clock = Path(models), clock
        self.meta, self.swaps = None, []

    def take_newest(self):
        names = sorted(p.name for p in self.models.glob("v*.npz"))
        if not names or (self.meta is not None and names[-1] == f"v{self.meta['version']:03d}.npz"):
            return
        start = self.clock()
        weights, self.meta = from_npz((self.models / names[-1]).read_bytes())
        load(self.model, weights)
        end = self.clock()
        about = {"version": self.meta["version"], "head": "head" in self.meta["edges"]}
        self.swaps.append(about | {"start": start, "seconds": end - start})

    @torch.inference_mode()
    def __call__(self, raw) -> tuple[float, bool]:
        """(score, alarm) of one window, from the fields of its messages."""
        x = data.encode({k: v[None] for k, v in raw.items()}, self.vocab)
        got = {"fill": top5_at_once(self.model, x)}
        if "head" in self.meta["edges"]:
            got["head"] = self.model.pack_outputs(x)[0]
        edges = self.meta["edges"]
        score = max((float(v) - edges[k][0]) / (edges[k][1] - edges[k][0]) for k, v in got.items())
        return score, score > self.meta["threshold"]


# ---- the replay ----


class Stream:
    """The car's own windows in the order of the drive, over and over, at the recorded speed.

    Where the recording has a hole, the next window follows at once (``joints``). The time since the
    last message with the same ID is the recorded one: across a hole it cannot be worked out again.
    """

    def __init__(self, folder: Path):
        info = car_info(folder)
        read_checked(folder, "local.npz", info["files"])
        raw = data.read_npz(Path(folder) / "local.npz", ("window_uid", *data.WINDOW_FIELDS))
        order = np.argsort(raw["window_uid"])
        ts = raw["ts"][order]
        self.raw = {k: raw[k][order] for k in data.WINDOW_FIELDS if k != "ts"}
        pause, usual = ts[1:, 0] - ts[:-1, -1], np.median(np.diff(ts, axis=1))
        joined = (pause > 0) & (pause < NEXT_S)
        self.joints = int((~joined).sum())
        pause = np.concatenate([[0.0], np.where(joined, pause, usual)])
        self.ends = np.cumsum(ts[:, -1] - ts[:, 0] + pause)  # of every window, in seconds
        self.period = self.ends[-1] + usual

    def due(self, i: int) -> float:
        """When the last message of window ``i`` arrives, in seconds from the start."""
        loop, i = divmod(i, len(self.ends))
        return loop * self.period + self.ends[i]

    def window(self, i: int) -> dict:
        i %= len(self.ends)
        return {k: v[i] for k, v in self.raw.items()}


def replay(stream, judge, over, *, max_wait_s=1.0, clock=time.monotonic, sleep=time.sleep):
    """Judge every window until ``over(seconds)``, then what has arrived by then and still waits.

    Returns (start, rows): a row per window that has arrived, with the version in use, when it was
    due, when the work on it began and ended, its score and the alarm. A window is lost when its
    turn comes too late; it has no end. A change of the model comes before the turn, so it counts
    as waiting. The times are seconds from ``start``.
    """
    waiting, arrived, rows, ended = deque(), 0, [], False
    judge.take_newest()
    start = clock()
    while True:
        now = clock() - start
        while not ended and stream.due(arrived) <= now:
            waiting.append(arrived)
            arrived += 1
        ended = ended or over(now)
        if not waiting:
            if ended:
                return start, rows
            sleep(max(0.0, stream.due(arrived) - (clock() - start)))
            continue
        judge.take_newest()
        i, begin = waiting.popleft(), clock() - start
        row = (i, judge.meta["version"], stream.due(i), begin)
        if begin - stream.due(i) > max_wait_s:
            rows.append((*row, np.nan, np.nan, False))
            continue
        score, alarm = judge(stream.window(i))
        rows.append((*row, clock() - start, score, alarm))


ROW = [("window", "i8"), ("version", "i4"), ("due", "f8"), ("begin", "f8"), ("end", "f8")]
ROW += [("score", "f8"), ("alarm", "?")]


def run(c: dict):
    """detector.yaml: data, models, out, threads, and either seconds or until (a file)."""
    torch.set_num_threads(int(c.get("threads", 1)))
    out, stop = Path(c["out"]), Path(c["until"]) if c.get("until") else None
    if stop is not None and stop.exists():
        raise SystemExit(f"{stop} is there already: it would end this run at once")
    out.mkdir(parents=True)
    info = car_info(c["data"])
    stream, judge = Stream(c["data"]), Judge(info, c["models"])
    while not any(Path(c["models"]).glob("v*.npz")):  # the trainer has to hand over the first one
        if stop is not None and stop.exists():
            raise SystemExit(f"{info['car']}: the run is over and no model has come")
        time.sleep(0.1)
    judge.take_newest()
    for i in range(int(c.get("warm_up", 20))):  # the first windows are slow in every program
        judge(stream.window(i))
    first = judge.swaps.pop()

    def over(now):
        return stop.exists() if stop is not None else now >= float(c["seconds"])

    start, rows = replay(stream, judge, over, max_wait_s=float(c.get("max_wait_s", 1.0)))
    np.savez(out / "windows.npz", rows=np.array(rows, dtype=ROW))
    about = {"car": info["car"], "config": c, "start": start, "joints": stream.joints}
    about |= {"first": {k: first[k] for k in ("version", "head")}}
    about["swaps"] = [s | {"start": s["start"] - start} for s in judge.swaps]
    about |= {"cores": sorted(os.sched_getaffinity(0)), "usage": usage()}
    data.write_json(out / "detector.json", about)
    lost = sum(np.isnan(r[4]) for r in rows)
    print(
        f"{info['car']}: {len(rows)} windows, {lost} lost, {len(judge.swaps)} new models",
        flush=True,
    )


def prepare(args):
    weights, _ = from_npz(args.weights.read_bytes())
    log = EventLog(args.models.with_suffix(".jsonl"), src="prepare")
    hand_over = Calibrator(args.data, args.models, log)
    print(hand_over(args.version, weights, not args.fill_only), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="what", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, required=True)
    p = sub.add_parser("prepare")
    for name in ("data", "weights", "models"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--version", type=int, default=60)
    p.add_argument("--fill-only", action="store_true", help="it has not learned the pack's scores")
    args = parser.parse_args(argv)
    if args.what == "prepare":
        prepare(args)
    else:
        run(yaml.safe_load(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
