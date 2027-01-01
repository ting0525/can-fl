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
        row = {"t": self.clock(), "mono": time.monotonic(), **self.common, "event": event, **fields}
        line = json.dumps(row, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def usage(cgroup=Path("/sys/fs/cgroup"), net=Path("/proc/net/dev")) -> dict:
    """What this program has used so far: seconds of CPU, and the most memory at one time.

    Inside a container there is more: memory and CPU of the whole container, and the bytes that
    went through its network interfaces (packet headers included). Outside, those would count
    other programs too, so they are left out.
    """
    import resource  # not on Windows

    used = resource.getrusage(resource.RUSAGE_SELF)
    # not ``ru_maxrss``: a program that a large program has started inherits the size of that one
    status = Path("/proc/self/status").read_text().splitlines()
    peak = next(int(x.split()[1]) for x in status if x.startswith("VmHWM"))
    out = {"cpu_s": used.ru_utime + used.ru_stime, "max_rss_mib": peak / 1024}
    if (cgroup / "memory.peak").is_file():  # the top of a container's own tree, never the host's
        cpu = dict(line.split() for line in (cgroup / "cpu.stat").read_text().splitlines())
        out["pod_cpu_s"] = int(cpu["usage_usec"]) / 1e6
        out["pod_peak_mib"] = int((cgroup / "memory.peak").read_text()) / 2**20
        rows = [line.partition(":") for line in net.read_text().splitlines()[2:]]
        counts = [v.split() for name, _, v in rows if name.strip() != "lo"]
        out["pod_received_mib"] = sum(int(v[0]) for v in counts) / 2**20
        out["pod_sent_mib"] = sum(int(v[8]) for v in counts) / 2**20
    return out


def memory_left() -> float:
    """GiB that the whole machine could still give away."""
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(x.split()[1]) for x in lines if x.startswith("MemAvailable")) / 2**20


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
