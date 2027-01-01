"""小電腦跑不跑得動學生模型：判斷一窗要多久、訓練一步要多久、兩件事一起做會不會漏窗。

不用 ROAD 資料（用隨機的窗），也不用網路。樹莓派要裝 64 位元的 Raspberry Pi OS（Lite 就可以），
先裝 uv（https://docs.astral.sh/uv/），再從專案資料夾：

    uv venv --python 3.11 ~/pi-venv
    uv pip install --no-config -p ~/pi-venv "torch==2.7.1" "numpy<2" pandas scikit-learn pyyaml
    PYTHONPATH=src ~/pi-venv/bin/python scripts/edge_speed.py --out speed.json

- PyTorch 要用 2.7.1。比較新的版本在第四代（Cortex-A72）一匯入就停，訊息是 Illegal instruction
  （pytorch 的 issue 176993）；2.11 以後的檔還帶著樹莓派用不到的 CUDA，大四倍。第五代也用同一版。
- numpy 要 1.x：``canfl.student.data.encode`` 在 2.x 會停。
- ``--no-config``：不然 uv 會照專案的設定，硬要 PyTorch 2.11。

一窗 128 則訊息，在 ROAD 大約是 53 毫秒的車流，窗不重疊，所以判斷一窗要比 53 毫秒快。
「一起做」：判斷和訓練各是一個程式，各綁幾顆核心；每 53 毫秒來一個新的窗，量從窗到齊到判斷完的時間。
排隊超過 1 秒就算漏掉最舊的那一窗。

判斷有三種算法（``WAYS``）。只有第一種的成績量過，另外兩種只看速度，不能直接拿來用：填空是守沒教過的
攻擊的，少算就可能少抓。訓練程式放的窗數跟最大的那台車一樣多，量到的記憶體才像真的。
"""

import argparse
import json
import multiprocessing as mp
import os
import platform
import time
from collections import deque
from pathlib import Path

import numpy as np

WINDOW_MS, MAX_WAIT_MS = 53.0, 1000.0
IDS = 105  # ROAD 正常資料裡的 ID 數，加上「沒看過」剛好是學生模型的大小（598,304 個參數）
HELD, PACK = 29013, 8192  # 最大那台車的正常窗、知識包的窗
WAYS = {  # 名稱: (填空分幾次算, 說明)；每一種都再加老師教的分數 1 次
    "full": (8, "現在的做法，填空 8 次＋分數 1 次"),
    "half": (4, "填空 4 次＋分數 1 次，成績還沒驗證"),
    "score": (0, "只算分數 1 次，沒教過的攻擊會少抓很多"),
}


def read(path):
    try:
        return Path(path).read_text().strip("\x00\n")
    except OSError:
        return None


def celsius():
    value = read("/sys/class/thermal/thermal_zone0/temp")
    return None if value is None else int(value) / 1000


def machine():
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    import torch

    return {
        "torch": torch.__version__,
        "model": read("/proc/device-tree/model") or platform.processor() or platform.machine(),
        "cpus": os.cpu_count(),
        "memory_gib": round(memory, 1),
        "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "max_khz": read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
    }


def setup(cores):
    """這個程式只用 ``cores`` 這幾顆核心；回傳 (模型, 隨機的窗)。"""
    os.sched_setaffinity(0, cores)
    import torch

    from canfl.student import fm_train
    from canfl.student.model import Windows

    torch.set_num_threads(len(cores))
    torch.manual_seed(0)
    width, layers = fm_train.SIZES["M"]
    model = fm_train.FMStudent(IDS + 1, width=width, layers=layers, dense=True)
    rng = np.random.default_rng(0)

    def windows(n):
        return Windows(
            torch.as_tensor(rng.integers(0, IDS + 1, (n, 128))),
            torch.as_tensor(rng.integers(0, 256, (n, 128, 8))),
            torch.full((n, 128), 8),
            torch.as_tensor(rng.random((n, 128, 2)), dtype=torch.float32),
        )

    return torch, model, windows


def summary(ms):
    ms = np.asarray(ms)
    keys = ("median", "p95", "p99", "max")
    return dict(zip(keys, np.round(np.percentile(ms, [50, 95, 99, 100]), 1).tolist(), strict=True))


def judge_once(torch, model, x, way):
    """車上判斷一窗要算的。``full`` 就是 ``canfl.car.detector`` 的做法，用同一個函式。"""
    from canfl.car.detector import top5_at_once
    from canfl.student.model import SCORE_GROUPS, WINDOW, Windows

    times = WAYS[way][0]
    with torch.inference_mode():
        if times == SCORE_GROUPS:
            fill = top5_at_once(model, x)
        elif times:
            masks = torch.arange(times)[:, None] == torch.arange(WINDOW) % times
            many = Windows(*(v.expand(times, *v.shape[1:]) for v in x))
            fill = model.masked_nll(many, masks).topk(5).values.mean()
        else:
            fill = None
        return fill, model.pack_outputs(x)[0]


def detect_only(cores, way, count, out):
    torch, model, windows = setup(cores)
    model.eval()
    batch = [windows(1) for _ in range(8)]
    for x in batch:
        judge_once(torch, model, x, way)
    ms = []
    for i in range(count):
        start = time.perf_counter()
        judge_once(torch, model, batch[i % 8], way)
        ms.append(1000 * (time.perf_counter() - start))
    out.put({"way": way, "cores": len(cores), **summary(ms), "peak_mib": peak_mib()})


def peak_mib():
    """這個程式最多用過多少記憶體。不用 ``ru_maxrss``：它會把上一層程式的大小也算進來。"""
    from canfl.events import usage

    return round(usage()["max_rss_mib"])


def train(cores, pack, steps, out, stop=None):
    """``stop`` 給了就一直練到它被打開。"""
    torch, model, windows = setup(cores)
    from torch.nn import functional as F

    from canfl.student.model import random_mask

    cpu, draw = torch.device("cpu"), np.random.default_rng(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    held, packed = windows(HELD), windows(PACK) if pack else None
    mask_rng, seconds = torch.Generator().manual_seed(0), []
    model.train()
    while len(seconds) < steps + 1 or (stop is not None and not stop.is_set()):
        start = time.perf_counter()
        local = held.take(draw.integers(0, HELD, 32), cpu)
        loss = model.masked_nll(local, random_mask(32, mask_rng, cpu)).mean()
        if pack:
            other = packed.take(draw.integers(0, PACK, 32), cpu)
            loss = loss + F.mse_loss(
                model.pack_outputs(other, messages=True)[2], torch.zeros(32, 128)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        seconds.append(time.perf_counter() - start)
    value = round(float(np.median(seconds[1:])), 3)  # 第一步有暖機，不算
    out.put({"cores": len(cores), "pack": pack, "seconds_per_step": value, "peak_mib": peak_mib()})


def detect_live(cores, way, seconds, loaded, ready, out):
    """每 53 毫秒到一窗。回傳從到齊到判斷完的時間和漏掉的窗數。"""
    torch, model, windows = setup(cores)
    model.eval()
    batch = [windows(1) for _ in range(8)]
    for x in batch:
        judge_once(torch, model, x, way)
    loaded.set()
    ready.wait()
    start, queue, ms, lost, arrived = time.perf_counter(), deque(), [], 0, 0
    total = int(seconds * 1000 / WINDOW_MS)
    while arrived < total or queue:
        now = 1000 * (time.perf_counter() - start)
        while arrived < total and arrived * WINDOW_MS <= now:
            queue.append(arrived * WINDOW_MS)
            arrived += 1
        while queue and now - queue[0] > MAX_WAIT_MS:
            queue.popleft()
            lost += 1
        if not queue:
            time.sleep(0.001)
            continue
        due = queue.popleft()
        judge_once(torch, model, batch[arrived % 8], way)
        ms.append(1000 * (time.perf_counter() - start) - due)
    row = {"way": way, "cores": len(cores), "windows": total, "lost": lost}
    row |= summary(ms) if ms else {}
    out.put(row | {"celsius": celsius(), "peak_mib": peak_mib()})


def run(target, *args):
    out = mp.Queue()
    process = mp.Process(target=target, args=(*args, out))
    process.start()
    result = out.get()
    process.join()
    return result


def together(cpus, judging, way, seconds):
    """前 ``judging`` 顆核心判斷，其他的訓練（加知識包，最重的那一種）。"""
    stop, loaded, ready, slow, fast = mp.Event(), mp.Event(), mp.Event(), mp.Queue(), mp.Queue()
    trainer = mp.Process(target=train, args=(cpus[judging:], True, 3, slow, stop))
    live = (cpus[:judging], way, seconds, loaded, ready, fast)
    judge = mp.Process(target=detect_live, args=live)
    trainer.start()
    judge.start()
    loaded.wait()
    time.sleep(15)  # 兩邊都載入完、訓練已經在跑
    ready.set()
    row = fast.get()
    stop.set()
    work = slow.get()
    judge.join()
    trainer.join()
    return {"judge": row, "train": work}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("speed.json"))
    parser.add_argument("--ways", nargs="+", choices=tuple(WAYS), default=list(WAYS))
    parser.add_argument("--windows", type=int, default=300)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"停止：{args.out} 已經存在，不覆蓋")
    mp.set_start_method("spawn")
    cpus = sorted(os.sched_getaffinity(0))
    result = {"machine": machine(), "celsius_before": celsius(), "limit_ms": WINDOW_MS}
    print(json.dumps(result["machine"], ensure_ascii=False), flush=True)
    counts = sorted({1, 2, len(cpus)} & set(range(1, len(cpus) + 1)))
    result["judge_only"] = []
    for way in args.ways:
        print(f"\n{WAYS[way][1]}", flush=True)
        for n in counts:
            row = run(detect_only, cpus[:n], way, args.windows)
            result["judge_only"].append(row)
            ok = "來得及" if row["p99"] < WINDOW_MS else "來不及"
            print(
                f"  只判斷，{n} 核：中位數 {row['median']} ms、p99 {row['p99']} ms → {ok}",
                flush=True,
            )
    print()
    result["train_only"] = []
    for pack in (False, True):
        row = run(train, cpus, pack, args.steps)
        result["train_only"].append(row)
        name = "填空＋知識包" if pack else "只填空"
        print(
            f"只訓練，{len(cpus)} 核，{name}：一步 {row['seconds_per_step']} 秒、"
            f"記憶體最高 {row['peak_mib']} MiB",
            flush=True,
        )
    result["together"] = []
    for way in args.ways:
        print(f"\n{WAYS[way][1]}", flush=True)
        for n in range(1, len(cpus)):
            row = together(cpus, n, way, args.seconds)
            result["together"].append(row)
            live, work = row["judge"], row["train"]
            print(
                f"  一起做，{n} 核判斷、{len(cpus) - n} 核訓練："
                f"漏 {live['lost']}/{live['windows']} 窗、p99 {live.get('p99')} ms；"
                f"訓練一步 {work['seconds_per_step']} 秒；"
                f"記憶體最高 {live['peak_mib']}＋{work['peak_mib']} MiB",
                flush=True,
            )
    result["celsius_after"] = celsius()
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n寫好 {args.out}，溫度 {result['celsius_before']} → {result['celsius_after']} °C")


if __name__ == "__main__":
    main()
