"""Event log: JSON Lines, one event per line (docs/interfaces.md, section 7)."""

import json
import threading
import time
from pathlib import Path


class EventLog:
    def __init__(self, path: Path, clock=time.time, **common):
        """``common`` fields (run, src) are written into every line."""
        self.path, self.clock, self.common = Path(path), clock, common
        self._lock = threading.Lock()

    def __call__(self, event: str, **fields):
        row = {"t": self.clock(), **self.common, "event": event, **fields}
        line = json.dumps(row, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def usage() -> dict:
    """What this program has used so far: seconds of CPU, and the most memory at one time."""
    import resource  # not on Windows

    used = resource.getrusage(resource.RUSAGE_SELF)
    return {"cpu_s": used.ru_utime + used.ru_stime, "max_rss_mib": used.ru_maxrss / 1024}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
