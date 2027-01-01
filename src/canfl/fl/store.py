"""One experiment's folder on the server: every model version, every update, the event log."""

import json
import os
import time
from pathlib import Path

from canfl.events import EventLog
from canfl.types import Weights, sha256, to_npz


class Store:
    def __init__(self, root: Path, clock=time.time):
        self.root = Path(root)
        for name in ("models", "updates"):
            (self.root / name).mkdir(parents=True)  # an old experiment is never overwritten
        self.log = EventLog(self.root / "coordinator.jsonl", clock, src="coordinator")

    def _write(self, path: Path, data: bytes):
        """Under another name first, so that nobody can read half a file."""
        if path.exists():
            raise FileExistsError(path)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, path)

    def model_path(self, version: int) -> Path:
        return self.root / "models" / f"v{version:03d}.npz"

    def save_model(self, version: int, weights: Weights) -> dict:
        data = to_npz(weights, {"version": version})
        self._write(self.model_path(version), data)
        return {"version": version, "url": f"/models/{version}", "sha256": sha256(data)}

    def save_update(self, server_round: int, car: str, base_round: int, data: bytes):
        """Every update the server took, under the round in which it arrived."""
        name = f"r{server_round:03d}-{car}-from-r{base_round:03d}.npz"
        self._write(self.root / "updates" / name, data)

    def save_config(self, config: dict):
        text = json.dumps(config, ensure_ascii=False, indent=2)
        self._write(self.root / "config.json", text.encode())
