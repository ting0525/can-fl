"""2.3-16: host-1 CPU timing for the finalized Student (main-M) and the fill-only baseline (S1-M).

Replicates the timing inside ``fm_train`` (CPU, 2 threads, the first 128 development windows,
``score_windows`` with batch 32, one warm-up pass) but repeats the timed pass instead of timing it
once, and adds one-window-at-a-time latency. Thread counts 2 and 1 are both measured.

Only the 128 development windows are read; no test data is touched.

    PYTHONPATH=src python scripts/student_cpu_time.py --runs <dir with C1b/> \
        --shared <dir with manifest.json and dev.npz> --out cpu-time.json
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from canfl.student import fm_holdout, fm_train

SAMPLE = 128


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(len(v)),
    }


def time_run(run_dir, vocab, dev, repeats):
    cpu = torch.device("cpu")
    model, config, head = fm_holdout.load_model(run_dir, vocab, cpu)
    sample = dev.take(slice(0, SAMPLE), cpu)
    fm_train.score_windows(model, sample, cpu, head, batch=32)  # warm-up, as in fm_train
    batch32 = []
    for _ in range(repeats):
        start = time.perf_counter()
        fm_train.score_windows(model, sample, cpu, head, batch=32)
        batch32.append(1000 * (time.perf_counter() - start) / SAMPLE)
    single = []
    for i in range(SAMPLE):
        one = dev.take(slice(i, i + 1), cpu)
        start = time.perf_counter()
        fm_train.score_windows(model, one, cpu, head, batch=1)
        single.append(1000 * (time.perf_counter() - start))
    params = sum(p.numel() for p in model.parameters())
    return {
        "group": config["group"],
        "seed": config["seed"],
        "parameters": params,
        "head": bool(head),
        "batch32_ms_per_window": summarize(batch32),
        "single_window_ms": summarize(single),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--groups", default="main,S1")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")

    shared = json.loads((args.shared / "manifest.json").read_text(encoding="utf-8"))
    vocab = np.asarray(shared["id_vocab"])
    dev, _ = fm_train.load_windows(args.shared / "dev.npz", vocab, ("label", "recording_group"))
    started = time.monotonic()
    rows = []
    for threads in (2, 1):
        torch.set_num_threads(threads)
        for group in args.groups.split(","):
            for seed in args.seeds.split(","):
                row = time_run(args.runs / "C1b" / f"{group}-M-s{seed}", vocab, dev, args.repeats)
                row["threads"] = threads
                rows.append(row)
                b, s = row["batch32_ms_per_window"], row["single_window_ms"]
                print(
                    f"threads={threads} {group}-M-s{seed}: batch32 median"
                    f" {b['median']:.2f} ms/window, single median {s['median']:.2f} ms",
                    flush=True,
                )
    payload = {
        "host": platform.node(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "sample_windows": SAMPLE,
        "repeats": args.repeats,
        "seconds": time.monotonic() - started,
        "runs": rows,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
