"""S12：集中式蒸餾，跟不蒸餾比（D23）。

用法：uv run python -m canfl.distill.s12 [--seed 0] [--device cuda]

三組，都是在 5 台車合起來的本地資料上，從頭訓練 64 格的 LSTM 學生（二分類）：

- local：只用本地資料，等於 S8。
- hard：本地＋公開窗口，公開窗口用真實標籤。分得出進步是來自老師，還是只是多了公開資料。
- kd：本地＋公開窗口，公開窗口學老師的軟標籤（S11 交叉擬合的 logits）。
  kd_seen 改用老師看過答案的分數，只在 100% 和 1% Non-IID 跑。

- 公開資料按連續時間切 80/20（GroupKFold 的第一折）：80% 給 hard、kd 當額外資料，20% 當驗證集
  挑輪數和 T、λ。三組都用同一個 20%、同一個訓練函式（fit_mixed），先比驗證 F1，一樣時比驗證損失。
- kd 挑 T ∈ {1, 2, 4}、λ ∈ {0.5, 1, 2}；hard 只挑 λ。
- 本地資料跟 S8 一樣 5 組。零日攻擊（X1）在 100% 和 1% Non-IID 各做 4 種：用拿掉那種攻擊的
  知識包，本地資料和驗證集也拿掉同一種。
- 指標在測試集（老師窗口的最後 64 格）上算，可以直接跟 S7、S8 比。

每做完一組就寫進 ~/data/can-fl/outputs/s12-results.json，中斷後重跑會跳過做過的組合。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import DATA, load_processed
from canfl.data.split import load_split
from canfl.distill.pack import NAME, load_pack
from canfl.distill.train import fit_mixed, one_hot, rank, soft_targets
from canfl.results import Results, headline
from canfl.results import log as _log
from canfl.student.data import eval_windows, gather, pooled_local
from canfl.student.model import input_stats
from canfl.student.s08 import RUNS
from canfl.student.train import BATCH, EPOCHS, LR, StudentHead
from canfl.teacher.adapt import val_split
from canfl.teacher.probe import ATTACKS, score_held, score_task

GRID_T = (1.0, 2.0, 4.0)
GRID_LAM = (0.5, 1.0, 2.0)
X1_RUNS = (("iid", 1.0), ("noniid", 0.01))
SEEN_RUNS = (("iid", 1.0), ("noniid", 0.01))


def combos(group: str) -> list:
    if group == "local":
        return [None]
    if group == "hard":
        return [(1.0, lam) for lam in GRID_LAM]
    return [(t, lam) for t in GRID_T for lam in GRID_LAM]


def make_fit(group: str, pack: dict, stats: tuple, device: str, seed: int):
    """給 probe.score_task／score_held 用的 fit：在本地資料上訓練一組學生，挑驗證最好的。"""
    tr, va = val_split(pack["groups"])
    x_pub = pack["x"][tr].astype(np.float32)
    y_pub = (pack["label"][tr] != 0).astype(np.int64)
    logits = pack["logits_seen" if group == "kd_seen" else "logits"][tr]
    val = (pack["x"][va].astype(np.float32), (pack["label"][va] != 0).astype(np.int64))

    def fit(x, target, groups, n_classes):
        best, scores = None, {}
        for c in combos(group):
            if c is None:  # 只用本地：公開窗口給空的
                t, lam = 1.0, 1.0
                xp, q = x_pub[:0], np.zeros((0, n_classes), np.float32)
            else:
                t, lam = c
                xp = x_pub
                q = one_hot(y_pub, n_classes) if group == "hard" else soft_targets(logits, t)
            model, epoch, hist = fit_mixed(
                x, target, xp, q, n_classes, stats, val, device, seed, T=t, lam=lam
            )
            h = hist[epoch - 1]
            chosen = {"epoch": epoch} if c is None else {"T": t, "lam": lam, "epoch": epoch}
            label = ",".join(f"{k}={v:g}" for k, v in chosen.items() if k != "epoch") or "local"
            scores[label] = {"val": h["val"], "val_loss": h["val_loss"], "epoch": epoch}
            if best is None or rank(h) > rank(best[0]):
                best = (h, model, chosen)
        h = best[0]
        chosen = {**best[2], "val": h["val"], "val_loss": h["val_loss"]}
        return StudentHead(best[1], device), chosen, scores

    return fit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    meta, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta["segments"]]
    pub_starts, _ = eval_windows(blocks, injected, attacks, "public")
    test_starts, y_test = eval_windows(blocks, injected, attacks, "test")
    stats = input_stats(gather(counts, pub_starts))  # 跟 S8 一樣用全部公開資料
    x_test = gather(counts, test_starts)
    kdir = DATA / "knowledge"
    packs = {None: load_pack(kdir / f"{NAME}-split{args.seed}.npz")[0]}
    for held in ATTACKS:
        packs[held] = load_pack(kdir / f"{NAME}-split{args.seed}-x1-{held}.npz")[0]

    config = {
        "split_seed": args.seed,
        "teacher": NAME,
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "grid_t": list(GRID_T),
        "grid_lam": list(GRID_LAM),
        "selection": "驗證 F1 最高，一樣時驗證損失最低",
        "version": 2,
    }
    res = Results(DATA / "outputs" / "s12-results.json", config)

    def run(section, key, fn, group, pack, *a):
        if res.has(section, key):
            return
        t0 = time.perf_counter()
        r = fn(*a, make_fit(group, pack, stats, args.device, args.seed))
        r.pop("dim", None)
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        res.put(section, key, r)
        _log(f"{key}：{headline(r)}，挑到 {r['chosen']}，{r['fit_s']} 秒")

    plan = [(s, f, g) for s, f in RUNS for g in ("local", "hard", "kd")]
    plan += [(s, f, "kd_seen") for s, f in SEEN_RUNS]
    for setting, fraction, group in plan:
        starts, y, cars = pooled_local(blocks, injected, attacks, setting, fraction)
        x = gather(counts, starts)
        key = f"{setting}-{fraction:g}-{group}"
        run("main", key, score_task, group, packs[None], "A", x, x_test, y, cars, y_test)
    for setting, fraction in X1_RUNS:
        starts, y, cars = pooled_local(blocks, injected, attacks, setting, fraction)
        x = gather(counts, starts)
        for held in ATTACKS:
            for group in ("local", "hard", "kd"):
                key = f"{setting}-{fraction:g}-{held}-{group}"
                run("x1", key, score_held, group, packs[held], held, x, x_test, y, cars, y_test)
    _log(f"全部完成，結果在 {res.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
