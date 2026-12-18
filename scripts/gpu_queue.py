"""Run a growing job list on host 2's idle GPUs (2.2-21 / 2.3-17; based on student_fm_queue.py).

Each line of the jobs file is ``name<TAB>command`` or ``name<TAB>after=a,b<TAB>command``; a job
with ``after=`` starts only when every listed job has a ``.done`` marker. The file is re-read
every loop, so jobs can be appended while the queue runs. A job is claimed by creating
``<state>/<name>.running`` atomically, so a job never runs twice; it ends as ``.done`` (exit 0)
or ``.failed``. A GPU counts as idle only if it has no compute processes, uses < 1 GB and is
< 10 % busy, and none of this queue's own jobs holds it. Logs go to ``<state>/<name>.log``
with ``/usr/bin/time -v`` statistics; the queue keeps going after a failure. It exits when no
job is running and nothing can start (all done, failed, or waiting on a failed job), or when
``<state>/STOP`` exists (running jobs are left to finish).

    python scripts/gpu_queue.py jobs.tsv --state ~/jobs-rr --max 3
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


def read_jobs(path):
    jobs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, rest = line.split("\t", 1)
        after = ()
        if rest.startswith("after="):
            deps, rest = rest.split("\t", 1)
            after = tuple(d for d in deps.removeprefix("after=").split(",") if d)
        jobs.append((name, after, rest))
    return jobs


def state_of(state, name):
    for marker in ("done", "failed", "running"):
        if (state / f"{name}.{marker}").exists():
            return marker
    return None


def claim(state, name):
    try:
        fd = os.open(state / f"{name}.running", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {time.strftime('%F %T')}\n".encode())
    os.close(fd)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--max", type=int, default=3)
    parser.add_argument("--min-ram-gib", type=float, default=7.0)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    running = {}
    while True:
        for name, (proc, gpu) in list(running.items()):
            code = proc.poll()
            if code is not None:
                marker = "done" if code == 0 else "failed"
                (args.state / f"{name}.{marker}").write_text(f"{code}\n", encoding="utf-8")
                (args.state / f"{name}.running").unlink(missing_ok=True)
                print(f"{time.strftime('%F %T')} {name} on GPU {gpu}: exit {code}", flush=True)
                del running[name]
        stop = (args.state / "STOP").exists()
        jobs = read_jobs(args.jobs)
        ready, blocked = [], 0
        for name, after, command in jobs:
            if state_of(args.state, name) is not None:
                continue
            deps = [state_of(args.state, d) for d in after]
            if all(d == "done" for d in deps):
                ready.append((name, command))
            elif not any(d == "failed" for d in deps):
                blocked += 1
        if not running and (stop or (not ready and not blocked)):
            break
        held = {gpu for _, gpu in running.values()}
        while ready and not stop and len(running) < args.max:
            free = idle_gpus(held)
            if not free or available_gib() < args.min_ram_gib:
                break
            name, command = ready.pop(0)
            if not claim(args.state, name):
                continue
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
            print(f"{time.strftime('%F %T')} start {name} on GPU {gpu}", flush=True)
            time.sleep(20)
        time.sleep(15)
    print(f"{time.strftime('%F %T')} queue finished", flush=True)


if __name__ == "__main__":
    main()
