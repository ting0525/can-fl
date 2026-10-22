"""S8：集中式 LSTM 學生，不蒸餾，當效果上限。

用法：uv run python -m canfl.student.s08 [--seed 0] [--device cpu] [--threads 4]

- 5 台車的本地資料合在一起訓練。100% 時 IID 和 Non-IID 是同一批資料，只跑一次；
  10%、1% 時兩種設定取到的資料不同，各跑一次。
- 任務 A（二分類）、B（五類）。100% 另做 X1：訓練時拿掉一種攻擊，跟老師的 S7、S7b 比。
- 挑輪數：用公開資料（老師窗口的最後 64 格）當驗證集，最多 30 輪，取驗證最好的那輪。
  公開資料在 FL 時每台車都拿得到，之後的步驟也用同一個做法。
- 指標跟老師一樣，在測試集（老師窗口的最後 64 格）上算。推論時間：CPU 單執行緒、批次 1。

每做完一組就寫進 ~/data/can-fl/outputs/s08-results.json，中斷後重跑會跳過做過的組合。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import DATA, load_processed
from canfl.data.split import load_split
from canfl.results import Results, headline
from canfl.results import log as _log
from canfl.student.data import eval_windows, gather, pooled_local
from canfl.student.model import StudentLSTM, input_stats, n_params
from canfl.student.train import BATCH, EPOCHS, LR, StudentHead, cpu_latency, fit_student
from canfl.teacher.probe import ATTACKS, TASKS, score_held, score_task

RUNS = (("iid", 1.0), ("iid", 0.1), ("noniid", 0.1), ("iid", 0.01), ("noniid", 0.01))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4, help="用 CPU 訓練時的執行緒數")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(args.threads)

    meta, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta["segments"]]
    pub_starts, y_pub = eval_windows(blocks, injected, attacks, "public")
    test_starts, y_test = eval_windows(blocks, injected, attacks, "test")
    x_pub, x_test = gather(counts, pub_starts), gather(counts, test_starts)
    stats = input_stats(x_pub)  # 標準化用公開資料，FL 時每台車都一樣
    n_channels = counts.shape[1]

    config = {"split_seed": args.seed, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "version": 1}
    res = Results(DATA / "outputs" / "s08-results.json", config)

    def fit_for(val_x, val_y):
        def fit(x, target, groups, n_classes):
            model, epoch, history = fit_student(
                x, target, n_classes, stats, (val_x, val_y), args.device, args.seed
            )
            return StudentHead(model, args.device), {"epoch": epoch}, {"history": history}

        return fit

    for setting, fraction in RUNS:
        starts, y, cars = pooled_local(blocks, injected, attacks, setting, fraction)
        x = gather(counts, starts)
        counts_by_class = np.bincount(y, minlength=5).tolist()
        for task in TASKS:
            key = f"{setting}-{fraction:g}-{task}"
            if res.has("main", key):
                continue
            val_y = (y_pub != 0).astype(np.int64) if task == "A" else y_pub
            t0 = time.perf_counter()
            r = score_task(task, x, x_test, y, cars, y_test, fit_for(x_pub, val_y))
            r.pop("dim")
            r.update(windows=len(y), by_class=counts_by_class)
            r["fit_s"] = round(time.perf_counter() - t0, 1)
            res.put("main", key, r)
            epoch = r["chosen"]["epoch"]
            _log(f"{key}（{len(y)} 個窗口）：{headline(r)}，第 {epoch} 輪，{r['fit_s']} 秒")

    starts, y, cars = pooled_local(blocks, injected, attacks, "iid", 1.0)
    x = gather(counts, starts)
    for held in ATTACKS:
        key = f"x1-{held}"
        if res.has("x1", key):
            continue
        k = ATTACKS.index(held) + 1
        keep = y_pub != k  # 驗證集也拿掉那種攻擊，挑輪數時才不會偷看到
        val = (x_pub[keep], (y_pub[keep] != 0).astype(np.int64))
        t0 = time.perf_counter()
        r = score_held(held, x, x_test, y, cars, y_test, fit_for(*val))
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        res.put("x1", key, r)
        _log(f"X1 {key}：{headline(r)}，{r['fit_s']} 秒")

    if not res.has("model", "latency"):
        model = StudentLSTM(n_channels, 2, mean=stats[0], std=stats[1])
        lat = cpu_latency(model, n_channels)
        size = {"params": n_params(model), "bytes_fp32": 4 * n_params(model)}
        res.put("model", "latency", {**lat, **size})
        med, p95 = lat["median_ms"], lat["p95_ms"]
        _log(f"推論時間（CPU 單執行緒、批次 1）：中位數 {med} ms，p95 {p95} ms")
        _log(f"參數 {size['params']:,} 個")
    _log(f"全部完成，結果在 {res.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
