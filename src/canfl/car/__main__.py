"""Run one car: python -m canfl.car --config car.yaml

run: full-s0
car: car1_road_A
server: http://server:8000
data: /data/car          # this car's own folder and nothing else
seed: 0
log: /logs/car1_road_A.jsonl
threads: 1
device: cpu
reserve_s: 5
patience_s: 900          # stop after so long without the server
models: null             # a new folder: every new model goes to the detector, with its threshold
"""

import argparse
from pathlib import Path

import torch
import yaml

from canfl.car.agent import Agent
from canfl.car.detector import Calibrator
from canfl.car.trainer import StudentTrainer
from canfl.events import EventLog, usage
from canfl.transport.http import HttpTransport


def build(c: dict) -> Agent:
    torch.set_num_threads(int(c.get("threads", 1)))
    trainer = StudentTrainer(c["data"], c["seed"], c.get("device", "cpu"))
    if trainer.car.name != c["car"]:
        raise SystemExit(f"{c['data']} belongs to {trainer.car.name}, not to {c['car']}")
    log = EventLog(c["log"], run=c["run"], src=c["car"])
    waits = {k: float(c.get(k, v)) for k, v in (("reserve_s", 5), ("patience_s", 900))}
    hand_over = Calibrator(c["data"], c["models"], log) if c.get("models") else None
    link = HttpTransport(c["server"])
    return Agent(c["car"], c["run"], link, trainer, log, on_model=hand_over, **waits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    agent = build(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    agent.run()
    agent.log("usage", **usage())
    print(f"{agent.car}: finished with version {agent.version}", flush=True)


if __name__ == "__main__":
    main()
