"""Run the server of one experiment: python -m canfl.fl --config run.yaml --out runs/<name>

run: full-s0                       # name of the run; the cars must give the same one
fleet: /data/fleet                 # folder written by canfl.fleet.export
cars: [car1_road_A, car2_road_B]   # left out: every car of the fleet
pack: K-all                        # null: no distillation
seed: 0
start: null                        # go on from a later model of the fleet (canfl.fleet.export
first_round: 0                     # --later), which has this many rounds behind it
rounds: 60
scores_from: 50
share: 0.30
deadline_s: 120                    # null: wait for every car (reference)
deadline_scores_s: 240             # rounds with the pack; left out: the same as deadline_s
wait_deadline: false               # true: a round ends only at its deadline, never early
check_version: true
adaptive_work: true
heartbeat_s: 2
max_time_s: null
faults: null                       # a plan of canfl.fleet.faults, injected at this server

The server needs numpy and pyyaml, no torch: the first model is a file of the fleet.
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from canfl.events import usage
from canfl.fl.coordinator import FINISHED, WAITING, Coordinator, RunConfig
from canfl.fl.faulty import FaultyCoordinator
from canfl.fl.server import Server
from canfl.fl.store import Store
from canfl.types import from_npz, read_checked, sha256


def build(settings: dict, out: Path):
    """(coordinator, {pack id: file})"""
    settings = dict(settings)
    fleet, name, plan, start = (settings.pop(k, None) for k in ("fleet", "pack", "faults", "start"))
    fleet = Path(fleet)
    info = json.loads((fleet / "fleet.json").read_text(encoding="utf-8"))
    cars = tuple(settings.pop("cars", None) or info["cars"])
    config = RunConfig(cars=cars, **settings)
    first = start or f"init/seed{config.seed}.npz"
    initial, meta = from_npz(read_checked(fleet, first, info["files"]))
    if meta.get("version", 0) != config.first_round:
        raise ValueError(f"{first} does not have {config.first_round} rounds behind it.")
    pack, packs = None, {}
    if name is not None:
        content = read_checked(fleet, f"packs/{name}.npz", info["files"])
        packs = {name: fleet / f"packs/{name}.npz"}
        pack = {"id": name, "url": f"/packs/{name}", "sha256": sha256(content)}
    held = {car: info["cars"][car]["local"] for car in cars}
    source = {k: info[k] for k in ("local_uid_sha256", "pack_uid_sha256")} | {"start": first}
    if plan is not None:
        plan = json.loads(Path(plan).read_text(encoding="utf-8"))
        source["faults"] = plan
    server = Coordinator(config, Store(out), initial, pack, held, source=source)
    return server if plan is None else FaultyCoordinator(server, plan), packs


def wait(server, condition, seconds=None):
    """True when ``condition()`` holds, False after ``seconds``. A failed server stops here."""
    end = None if seconds is None else time.monotonic() + seconds
    while not condition():
        if server.failure is not None:
            raise SystemExit(f"{server.coordinator.config.run}: stopped, {server.failure!r}")
        if end is not None and time.monotonic() > end:
            return False
        time.sleep(0.1)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--start-s", type=float, default=900.0, help="for all cars to appear")
    parser.add_argument("--linger-s", type=float, default=120.0, help="for the last model")
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    coordinator, packs = build(settings, args.out)
    run, cars = coordinator.config.run, set(coordinator.config.cars)
    with Server(coordinator, packs, args.host, args.port) as server:
        print(f"{run}: {server.url}", flush=True)
        if not wait(server, lambda: coordinator.status != WAITING, args.start_s):
            raise SystemExit(f"{run}: never started, only {sorted(coordinator.online)} came")
        wait(server, lambda: coordinator.status == FINISHED)
        # every car fetches the last model and says so; one that is really gone is not waited for
        wait(server, lambda: cars <= coordinator.told, args.linger_s)
    coordinator.store.log("usage", **usage())
    missing = sorted(cars - coordinator.told)
    print(f"{run}: finished, version {coordinator.version}, not told: {missing}", flush=True)


if __name__ == "__main__":
    main()
