"""2.2-15：用 Moriano 等 2026（JISA）公開的程式重跑他們的 4 個方法（13 個偽裝錄製 × 180 組窗口）。

他們的程式（MIT，github.com/pmoriano/benchmarking-unsupervised-online-IDS-masquerade-attacks
@695a24e）放在 repo 外的 ~/data/can-fl/external/moriano/repo，這裡只 import 它的 code/helpers.py，
打分函式一行都不改。缺的只有兩件事，照論文補：
1. `signal_based_preprocess_functions.capture_to_mv_signal_timeseries`：他們沒公開（helpers.py 從
   /home/cloud/Projects/CAN/detect/ 匯入）。照論文 §4.2.1 T1：用 ROAD 已解碼的訊號
   （road/signal_extractions，論文 §4.4「The ROAD dataset also provides already translated CAN time
   series」），每個訊號線性內插到 100 Hz 的共同時間軸（「we linearly interpolated them in common
   timesteps … a common frequency of 100Hz」）。時間軸從 0 到最後一條報文，每 0.01 秒一點；
   訊號第一次出現前、最後一次之後用邊界值（np.interp）。丟常數訊號、min-max 正規化由
   helpers.py 自己做。
2. 資料路徑：他們寫死在自己的機器上；這裡直接把錄製名稱、訓練結果、攻擊區間傳給打分函式，
   跟他們的 streaming-detector-*-ROAD.py 傳的一樣。訓練錄製照論文 §4.4 用
   ambient_highway_street_driving_long；測試照論文表 1 的 13 個偽裝錄製；
   攻擊區間用 ROAD signal_extractions/attacks/metadata.json 的 injection_interval。

要用他們固定的版本跑（Python 3.8、numpy 1.20.3、pandas 1.4.1、scipy 1.5.3、scikit-learn 0.23.2、
clusim 0.4；舊版 scipy 的 Mann-Whitney 預設單尾，新版改成雙尾）。
環境在 ~/data/can-fl/external/moriano/venv：
  PY=~/data/can-fl/external/moriano/venv/Scripts/python.exe
  $PY -I scripts/moriano_rerun.py [--variant hz100] train  # 訓練錄製的相關矩陣
  $PY -I scripts/moriano_rerun.py run --procs 10  # 4 方法 × 13 錄製，一個 JSON（格式同他們的）
輸出在 ~/data/can-fl/moriano-rerun/（不進 git）；彙總表用 scripts/moriano_compare.py。
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import os
import pickle
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

# 每個行程單執行緒（要在 import numpy 前設；子行程重新 import 時也會設）：多行程平行時，
# OpenBLAS 預設的多執行緒會讓 CPU 超額（11/17 在共用的主機二把負載衝到 36），TTW 也會失真
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path.home() / "data" / "can-fl"
SIG = DATA / "raw" / "road" / "road" / "signal_extractions"
CODE = DATA / "external" / "moriano" / "repo" / "code"
OUT = DATA / "moriano-rerun"
FREQ = 100
TRAIN = "ambient_highway_street_driving_long"
METHODS = ("distribution", "correlation", "DBSCAN", "AHC")  # 論文的 4 個方法，名稱同他們的執行檔
CAPTURES = (  # 論文表 1
    "correlated_signal_attack_1_masquerade",
    "correlated_signal_attack_2_masquerade",
    "correlated_signal_attack_3_masquerade",
    "max_engine_coolant_temp_attack_masquerade",
    "max_speedometer_attack_1_masquerade",
    "max_speedometer_attack_2_masquerade",
    "max_speedometer_attack_3_masquerade",
    "reverse_light_off_attack_1_masquerade",
    "reverse_light_off_attack_2_masquerade",
    "reverse_light_off_attack_3_masquerade",
    "reverse_light_on_attack_1_masquerade",
    "reverse_light_on_attack_2_masquerade",
    "reverse_light_on_attack_3_masquerade",
)


def variant() -> str:
    """前處理的兩種解讀（--variant；子行程靠環境變數繼承）：
    all：全部訊號（論文 §4.2.1 的字面）；
    hz100：只留發送頻率 ≥ 0.9 × 100 Hz 的 ID。依據：他們的函式參數叫 min_hz_msgs；論文表 4 的
    TTW（MatCorr-Distribution 0.36 ms）只有訊號數約幾十個才可能（全部訊號時筆電量到約 56 ms）；
    Moriano 2022 §III-D1 說 10 Hz「is the lowest frequency in the IDs in this dataset」，
    ROAD 其實有 70 個 ID 低於 10 Hz，表示低頻 ID 先被濾掉。0.9 是容忍：highway_long 的
    100 Hz ID 實測約 98 Hz（攻擊錄製 100 Hz；≥ 90 和 ≥ 99 選到的 ID 一樣）；
    hz100_4e7：hz100 再加回冷卻液攻擊的目標 ID 0x4e7（10 Hz，hz100 會濾掉）。不是論文的設定，
    是 11/17 使用者要的對照：他們的方法「看得到」被改的訊號時抓不抓得到冷卻液攻擊。"""
    return os.environ.get("MORIANO_VARIANT", "all")


EXTRA_IDS = {"hz100_4e7": {0x4E7}}  # 各前處理在頻率門檻之外另外保留的 ID


def _paths():
    v = variant()
    return (
        (OUT / "train.pkl", OUT / "raw")
        if v == "all"
        else (OUT / f"train-{v}.pkl", OUT / f"raw-{v}")
    )


@functools.lru_cache(maxsize=4)
def _series(cap: str):
    sub = "ambient" if cap.startswith("ambient_") else "attacks"
    df = pd.read_csv(SIG / sub / f"{cap}.csv")
    if variant().startswith("hz100"):
        rate = df["ID"].value_counts() / df["Time"].iloc[-1]
        keep = set(rate[rate >= 0.9 * FREQ].index) | EXTRA_IDS.get(variant(), set())
        df = df[df["ID"].isin(keep)]
    cols = [c for c in df.columns if c.startswith("Signal_")]
    timepts = np.arange(0, df["Time"].iloc[-1], 1 / FREQ)
    out, tups = [], []
    for aid, g in df.groupby("ID", sort=True):
        t = g["Time"].to_numpy()
        for k, c in enumerate(cols, 1):
            v = g[c].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            if ok.any():
                out.append(np.interp(timepts, t[ok], v[ok]))
                tups.append((int(aid), k))
    return np.column_stack(out), timepts, tups


def capture_to_mv_signal_timeseries(cap, dbc_path=None, min_hz_msgs=FREQ):
    """補上他們沒公開的函式（見檔頭）；回傳 (時間×訊號 矩陣, 時間點, [(ID, 第幾個訊號)])。"""
    if min_hz_msgs != FREQ:
        raise ValueError("只支援 100 Hz（論文 §4.2.1）")
    return _series(cap)


shim = types.ModuleType("signal_based_preprocess_functions")
shim.capture_to_mv_signal_timeseries = capture_to_mv_signal_timeseries
sys.modules["signal_based_preprocess_functions"] = shim
sys.path.insert(0, str(CODE))
import helpers as H  # noqa: E402  他們的程式

_TRAIN = {}


def cmd_train(_a):
    t0 = time.time()
    corr, signals = H.compute_correlation_training(TRAIN, None, FREQ)  # 同他們的執行檔
    tr = {"corr": corr[0], "signals": signals, "sample": H.upper(corr[0])}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(_paths()[0], "wb") as f:
        pickle.dump(tr, f)
    print(f"train ({variant()}): {len(signals)} signals, {time.time() - t0:.0f} s")


def _init():
    with open(_paths()[0], "rb") as f:
        _TRAIN.update(pickle.load(f))


def _task(job):
    method, cap = job
    f = _paths()[1] / f"results_{cap}_{method}_ROAD.json"
    if f.exists():
        return f"skip {f.name}"
    meta = json.loads((SIG / "attacks" / "metadata.json").read_text(encoding="utf-8"))
    interval = meta[cap]["injection_interval"]
    tr, res, t0 = _TRAIN, {}, time.time()
    for window in np.arange(50, 450, 50):  # 同 helpers.process_testing_captures_parallel_*
        for offset in np.arange(10, window + 10, 10):
            with contextlib.redirect_stdout(io.StringIO()):
                if method == "distribution":
                    args = (tr["sample"], interval)
                    gt, pp, ttw = H.process_testing_capture_distribution_ROAD(
                        cap, None, FREQ, window, offset, *args
                    )
                elif method == "correlation":
                    args = ([tr["corr"]], tr["signals"], interval)
                    gt, pp, ttw = H.process_testing_capture_correlation_ROAD(
                        cap, None, FREQ, window, offset, *args
                    )
                elif method == "DBSCAN":
                    gt, pp, ttw = H.process_testing_capture_DBSCAN_ROAD(
                        cap, None, FREQ, window, offset, interval
                    )
                else:
                    args = (tr["corr"], tr["signals"], interval)
                    gt, pp, ttw = H.process_testing_capture_AHC_ROAD(
                        cap, None, FREQ, window, offset, *args
                    )
            res[f"{window}-{offset}"] = {
                "ground_truth": [int(x) for x in gt],
                "predict_proba": [float(x) for x in pp],
                "ttw": float(ttw),
            }
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(res), encoding="utf-8")
    tmp.replace(f)
    return f"done {f.name} {time.time() - t0:.0f} s"


def cmd_run(a):
    methods = a.methods.split(",") if a.methods else METHODS
    caps = [c for c in CAPTURES if not a.only or a.only in c]
    jobs = [(m, c) for m in methods for c in caps]
    if a.reverse:  # 另一組行程（或另一台機器）從尾端做，跟正向的在中間會合；做完的檔會跳過
        jobs = jobs[::-1]
    with Pool(a.procs, initializer=_init) as pool:
        for msg in pool.imap_unordered(_task, jobs):
            print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--variant", default="all", choices=("all", "hz100", "hz100_4e7"), help="見 variant()"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    r = sub.add_parser("run")
    r.add_argument("--procs", type=int, default=10)
    r.add_argument("--methods", default="", help="逗號分隔；預設 4 個都跑")
    r.add_argument("--only", default="", help="只跑名稱含這個字串的錄製（試跑用）")
    r.add_argument("--reverse", action="store_true", help="工作清單倒過來做")
    a = p.parse_args()
    os.environ["MORIANO_VARIANT"] = a.variant  # 在開子行程前設，子行程會繼承
    {"train": cmd_train, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
