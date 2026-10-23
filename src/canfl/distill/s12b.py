"""S12b：學生加上擾動窗口（D24）。

用法：先跑 canfl.distill.augment，再 uv run python -m canfl.distill.s12b [--seed 0] [--device cuda]

兩組（S12 的 hard、kd 當對照，直接引用 S12 的數字）：

- aug_kd：公開窗口（80%）＋擾動窗口，都學老師的軟標籤。
- aug_hard：一樣的窗口，公開窗口用真實標籤、擾動窗口一律標成攻擊，不用老師。
  如果它跟 aug_kd 一樣好，有效的是擾動本身，不是老師。

- 設定：本地資料 100%、1% Non-IID。已知攻擊用主包和主老師；零日 gear、RPM 用拿掉那種攻擊的包
  和老師，本地資料和驗證集也拿掉同一種。
- 擾動窗口只用來源窗口落在這包 80% 那份的；驗證集（20%）跟 S12 一樣，不放擾動窗口。
- 超參數格點、挑選規則跟 S12 一樣。

結果寫進 ~/data/can-fl/outputs/s12b-results.json 的 main、x1 兩區。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import DATA, load_processed
from canfl.data.split import load_split
from canfl.distill.augment import teacher_key
from canfl.distill.pack import NAME, load_pack
from canfl.distill.s12 import GRID_LAM, GRID_T
from canfl.distill.train import fit_mixed, one_hot, rank, soft_targets
from canfl.results import Results, headline
from canfl.results import log as _log
from canfl.student.data import eval_windows, gather, pooled_local
from canfl.student.model import input_stats
from canfl.student.train import StudentHead
from canfl.teacher.adapt import val_split
from canfl.teacher.probe import score_held, score_task

RUNS = (("iid", 1.0), ("noniid", 0.01))
HELD = ("gear", "rpm")
GROUPS = ("aug_kd", "aug_hard")


def public_and_augmented(pack: dict, aug: dict, held) -> tuple:
    """這包 80% 的公開窗口和來源落在其中的擾動窗口，以及 20% 的驗證集。"""
    tr, va = val_split(pack["groups"])
    use = np.isin(aug["base_starts"], pack["starts"][tr])
    pub = {
        "x": pack["x"][tr].astype(np.float32),
        "y": (pack["label"][tr] != 0).astype(np.int64),
        "logits": pack["logits"][tr],
        "x_aug": aug["x"][use].astype(np.float32),
        "logits_aug": aug[f"logits_{teacher_key(held)}"][use],
    }
    val = (pack["x"][va].astype(np.float32), (pack["label"][va] != 0).astype(np.int64))
    return pub, val


def make_fit(group: str, pub: dict, val: tuple, stats: tuple, device: str, seed: int):
    x_extra = np.concatenate([pub["x"], pub["x_aug"]])
    grid = (
        [(t, lam) for t in GRID_T for lam in GRID_LAM]
        if group == "aug_kd"
        else [(1.0, lam) for lam in GRID_LAM]
    )

    def fit(x, target, groups, n_classes):
        best, scores = None, {}
        for t, lam in grid:
            if group == "aug_kd":
                q = soft_targets(np.concatenate([pub["logits"], pub["logits_aug"]]), t)
            else:
                ones = np.ones(len(pub["x_aug"]), np.int64)
                q = one_hot(np.concatenate([pub["y"], ones]), n_classes)
            model, epoch, hist = fit_mixed(
                x, target, x_extra, q, n_classes, stats, val, device, seed, T=t, lam=lam
            )
            h = hist[epoch - 1]
            scores[f"T={t:g},lam={lam:g}"] = {"val": h["val"], "val_loss": h["val_loss"]}
            if best is None or rank(h) > rank(best[0]):
                best = (h, model, {"T": t, "lam": lam, "epoch": epoch})
        h, model, chosen = best
        chosen.update(val=h["val"], val_loss=h["val_loss"], augmented=len(pub["x_aug"]))
        return StudentHead(model, device), chosen, scores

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
    stats = input_stats(gather(counts, pub_starts))
    x_test = gather(counts, test_starts)
    kdir = DATA / "knowledge"
    with np.load(kdir / f"aug-split{args.seed}.npz") as z:
        aug = {k: z[k] for k in z.files}
    packs = {None: load_pack(kdir / f"{NAME}-split{args.seed}.npz")[0]}
    for held in HELD:
        packs[held] = load_pack(kdir / f"{NAME}-split{args.seed}-x1-{held}.npz")[0]

    # 跟擾動那一步共用結果檔，沿用它的設定，不然 Results 會當成新實驗、蓋掉老師的結果
    path = DATA / "outputs" / "s12b-results.json"
    res = Results(path, json.loads(path.read_text(encoding="utf-8"))["config"])

    def run(section, key, fn, group, held, *a):
        if res.has(section, key):
            return
        pub, val = public_and_augmented(packs[held], aug, held)
        t0 = time.perf_counter()
        r = fn(*a, make_fit(group, pub, val, stats, args.device, args.seed))
        r.pop("dim", None)
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        res.put(section, key, r)
        _log(f"{key}：{headline(r)}，挑到 {r['chosen']}，{r['fit_s']} 秒")

    for setting, fraction in RUNS:
        starts, y, cars = pooled_local(blocks, injected, attacks, setting, fraction)
        x = gather(counts, starts)
        for group in GROUPS:
            key = f"{setting}-{fraction:g}-{group}"
            run("main", key, score_task, group, None, "A", x, x_test, y, cars, y_test)
        for held in HELD:
            for group in GROUPS:
                key = f"{setting}-{fraction:g}-{held}-{group}"
                run("x1", key, score_held, group, held, held, x, x_test, y, cars, y_test)
    _log(f"全部完成，結果在 {res.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
