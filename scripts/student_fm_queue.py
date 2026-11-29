"""Run a queue of 2.3-11 jobs on host 2's idle GPUs (one job per GPU, nice, RAM check).

Each line of the jobs file is ``name<TAB>command``. A job is skipped when its marker file
``<state>/<name>.done`` exists. A GPU counts as idle only if it has no compute processes,
uses < 1 GB and is < 10 % busy, and none of this queue's own jobs holds it. Logs go to
``<state>/<name>.log`` with ``/usr/bin/time -v`` statistics; failures are recorded and the
queue keeps going with independent jobs.

    python scripts/student_fm_queue.py jobs.tsv --state ~/jobs-fmg/c1a --max 3
"""

import argparse
import os
import subprocess
import time
from pathlib import Path


def idle_gpus(held):
    rows = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    busy = set(
        subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    )
    out = []
    for row in rows:
        index, uuid, mem, util = (x.strip() for x in row.split(","))
        if uuid not in busy and int(mem) < 1024 and int(util) < 10 and index not in held:
            out.append(index)
    return out


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--max", type=int, default=3)
    parser.add_argument("--min-ram-gib", type=float, default=7.0)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    pending = []
    for line in args.jobs.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, command = line.split("\t", 1)
            if not (args.state / f"{name}.done").exists():
                pending.append((name, command))
    running = {}
    while pending or running:
        for name, (proc, gpu) in list(running.items()):
            code = proc.poll()
            if code is not None:
                marker = "done" if code == 0 else "failed"
                (args.state / f"{name}.{marker}").write_text(f"{code}\n", encoding="utf-8")
                print(f"{time.strftime('%H:%M:%S')} {name} on GPU {gpu}: exit {code}", flush=True)
                del running[name]
        held = {gpu for _, gpu in running.values()}
        while pending and len(running) < args.max:
            free = idle_gpus(held)
            if not free or available_gib() < args.min_ram_gib:
                break
            name, command = pending.pop(0)
            gpu = free[0]
            log = (args.state / f"{name}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(
                ["nice", "-n", "10", "/usr/bin/time", "-v", "bash", "-c", command],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
            )
            running[name] = (proc, gpu)
            held.add(gpu)
            print(f"{time.strftime('%H:%M:%S')} start {name} on GPU {gpu}", flush=True)
            time.sleep(20)
        time.sleep(15)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
