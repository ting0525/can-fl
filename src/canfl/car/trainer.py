"""Local training on one car's own windows, with the functions of the simulation (2.3-25).

The car's folder holds only its own data (``canfl.fleet.export``):

    car.json         name, number, ID list, Student size, sha256 of the two files below
    local.npz        its normal windows
    calibration.npz  its normal windows for the threshold (the detector uses them)
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from canfl.student import data, fm_fed, fm_train
from canfl.student.model import random_mask
from canfl.types import TrainConfig, TrainResult, Weights, from_npz, read_checked


class StudentTrainer:
    def __init__(self, folder: Path, seed: int, device: str = "cpu"):
        info = json.loads((Path(folder) / "car.json").read_text(encoding="utf-8"))
        for name in info["files"]:
            read_checked(folder, name, info["files"])
        self.vocab, self.device = np.asarray(info["id_vocab"]), torch.device(device)
        self.local, raw = fm_train.load_windows(Path(folder) / "local.npz", self.vocab)
        self.held = len(raw["window_uid"])
        self.car = fm_fed.Car(info["car"], info["index"], np.arange(self.held), seed, 0)
        width, layers = info["size"]
        self.model = fm_train.FMStudent(len(self.vocab), width=width, layers=layers, dense=True)
        self.model.to(self.device)
        self.seed, self.pack, self.target = seed, None, None
        self._step_s: dict[bool, float] = {}  # measured: with and without the pack
        self.passed_over = False

    def use_pack(self, content: bytes):
        raw, _ = from_npz(content)
        self.target = fm_fed.standardise(raw.pop("msg_nll"), len(raw["window_uid"]))
        self.pack = data.encode(raw, self.vocab)
        self.car.pack_size, self.car.queue = len(self.pack.ids), []

    def step_s(self, config: TrainConfig) -> float:
        """Seconds of one step in the last round of this kind; 0 when there was none yet."""
        return self._step_s.get(config.scores, 0.0)

    def train(self, weights: Weights, round_: int, config: TrainConfig, stop=None, limit_s=None):
        """One round (counted from 0). None: ``stop()`` said the work is not needed any more.

        ``limit_s``: a slow car stops in time, with fewer steps (D25). At least one step is done.
        """
        if config.scores and self.pack is None:
            raise ValueError("This round needs the knowledge pack.")
        start, given_up = time.monotonic(), False
        self.model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
        steps = fm_fed.steps_per_round(self.held, share=config.share)
        if not self.passed_over:
            # A run that starts later: what the rounds before would have drawn (windows and masks,
            # none of them used the pack) is thrown away, so this round draws as in a full run.
            for _ in range(config.first_round * steps):
                self.car.local_batch()
                random_mask(data.BATCH, self.car.masks, self.device)
            self.passed_over = True

        def go_on(done):
            nonlocal given_up
            given_up = stop is not None and stop()
            spent = time.monotonic() - start
            in_time = limit_s is None or spent + spent / done <= limit_s
            return in_time and not given_up

        loss, done = fm_fed.one_round(
            self.model,
            self.car,
            self.local,
            self.pack,
            self.target,
            self.device,
            steps,
            config.scores,
            round_ + 1,  # the simulation counts from 1
            go_on,
        )
        spent = time.monotonic() - start
        self._step_s[config.scores] = spent / done
        if given_up:
            return None
        return TrainResult(
            weights={
                k: v.detach().cpu().numpy().copy() for k, v in self.model.state_dict().items()
            },
            n_held=self.held,
            n_trained=done * data.BATCH,
            done=done / steps,
            train_s=spent,
            loss=loss,
        )
