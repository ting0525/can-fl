"""S11 知識包：老師對公開資料打分數，跟學生要看的窗口打包（D23）。

用法：uv run python -m canfl.distill.pack [--seed 0]

- 老師是 S7b 的 T2：MOMENT 本體不動，每個通道共用一個分類頭（每通道特徵 F4），二分類。
  超參數照 S7b 在公開資料上用分組交叉驗證挑。
- 主要的分數（logits）是交叉擬合的：公開資料按連續時間分 5 組，每個窗口由沒看過那一組的老師
  打分數。老師是用這些窗口訓練的，直接回頭打分數會幾乎都是 0 或 1，蒸餾學不到東西。
  全部資料訓練的老師打的分數另存在 logits_seen，S12 比較用。
- 零日攻擊另做 4 包（x1-攻擊）：老師訓練時拿掉那種攻擊，包裡也沒有它的窗口。
- 存 logits，學生端自己調溫度。label 是公開資料的五類標籤，只用來評估，學生蒸餾時不用。

輸出 ~/data/can-fl/knowledge/t2-binary-split0[-x1-攻擊].npz，老師的指標和知識包大小寫進
~/data/can-fl/outputs/s11-results.json，中斷後重跑會跳過做過的組合。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from canfl.data.preprocess import CLASSES, DATA, _git_commit, load_processed
from canfl.data.split import TARGET_BINS, TEACHER_BINS, load_split
from canfl.results import Results
from canfl.results import log as _log
from canfl.teacher.explore import CHANNEL_GRID
from canfl.teacher.heads import ChannelHead, fit_cv
from canfl.teacher.moment import REVISION
from canfl.teacher.probe import (
    ATTACKS,
    N_FOLDS,
    _moment_features,
    binary_metrics,
    windows_with_groups,
)

NAME = "t2-binary"
SOFT_BINS = (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0001)
SOFT_LABELS = ("<0.01", "0.01-0.1", "0.1-0.5", "0.5-0.9", "0.9-0.99", ">0.99")


def oof_logits(make, x: np.ndarray, t: np.ndarray, groups: np.ndarray, n_folds: int = N_FOLDS):
    """交叉擬合：每個窗口的分數來自沒看過它那一組的模型。make() 回傳還沒訓練的分類頭。"""
    out = None
    for tr, va in GroupKFold(n_folds).split(x, t, groups):
        z = make().fit(x[tr], t[tr]).predict_logits(x[va])
        if out is None:
            out = np.zeros((len(x), z.shape[1]), np.float32)
        out[va] = z
    return out


def student_windows(counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """老師窗口的最後 64 格，就是學生的輸入（D17）。回傳 [窗口, 64 格, 通道]。"""
    idx = starts[:, None] + np.arange(TEACHER_BINS - TARGET_BINS, TEACHER_BINS)
    return counts[idx].astype(np.uint16)


def build_pack(counts, starts, y, groups, x, held=None, make=None, grid=CHANNEL_GRID):
    """做一包。held 是要拿掉的攻擊（None 表示全部都用）。

    回傳 (知識包的陣列, 老師挑到的超參數, 交叉驗證分數, 全部資料訓練的老師)。
    """
    n_channels = counts.shape[1]
    make = make or (lambda **p: ChannelHead(2, n_channels=n_channels, **p))
    keep = np.ones(len(y), bool) if held is None else y != CLASSES.index(held)
    starts, y, groups, x = starts[keep], y[keep], groups[keep], x[keep]
    t = (y != 0).astype(np.int64)
    head, chosen, cv = fit_cv(make, grid, x, t, groups)
    pack = {
        "starts": starts,
        "x": student_windows(counts, starts),
        "logits": oof_logits(lambda: make(**chosen), x, t, groups),
        "logits_seen": head.predict_logits(x).astype(np.float32),
        "label": y.astype(np.int8),
        "groups": groups.astype(np.int32),
    }
    return pack, chosen, cv, head


def save_pack(path: Path, pack: dict, meta: dict) -> int:
    """存成壓縮的 npz，meta 是 JSON 字串。回傳檔案大小（位元組）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **pack)
    return path.stat().st_size


def load_pack(path: Path) -> tuple:
    """回傳 (陣列, meta)。"""
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


def attack_prob(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def soft_stats(logits: np.ndarray, y: np.ndarray) -> dict:
    """軟標籤的品質和分布：當成二分類的 F1、誤報率，介於 0.05 和 0.95 之間的比例，直方圖。"""
    p = attack_prob(logits)
    attack, pred = y != 0, p > 0.5
    tp = int((pred & attack).sum())
    fp = int((pred & ~attack).sum())
    fn = int((~pred & attack).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 4),
        "false_positive_rate": round(fp / max(int((~attack).sum()), 1), 4),
        "uncertain": round(float(((p > 0.05) & (p < 0.95)).mean()), 4),
        "histogram": dict(zip(SOFT_LABELS, np.histogram(p, SOFT_BINS)[0].tolist(), strict=True)),
    }


def test_metrics(head, x_test: np.ndarray, y_test: np.ndarray, held) -> dict:
    """全部資料訓練的老師在測試集上的表現。held 不是 None 時看那種攻擊抓到多少。"""
    p = head.predict_proba(x_test)[:, 1]
    pred = p > 0.5
    if held is None:
        return binary_metrics(y_test, pred, p)
    k = CLASSES.index(held)
    return {
        "held_out_detection": round(float(pred[y_test == k].mean()), 4),
        "seen_detection": round(float(pred[(y_test != 0) & (y_test != k)].mean()), 4),
        "false_positive_rate": round(float(pred[y_test == 0].mean()), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    meta_json, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta_json["segments"]]
    feat_dir = DATA / "features" / f"moment-{REVISION[:8]}-split{args.seed}"
    data = {}
    for part in ("public", "test"):
        starts, y, groups = windows_with_groups(blocks, part, injected, attacks)
        x = _moment_features(feat_dir / f"{part}-per-channel.npz", counts, starts, per_channel=True)
        data[part] = (starts, y, groups, x)
    starts, y, groups, x = data["public"]
    _, y_test, _, x_test = data["test"]

    config = {"teacher": NAME, "revision": REVISION, "split_seed": args.seed, "version": 1}
    res = Results(DATA / "outputs" / "s11-results.json", config)
    commit = _git_commit()
    for held in (None, *ATTACKS):
        key = "main" if held is None else f"x1-{held}"
        if res.has("packs", key):
            continue
        t0 = time.perf_counter()
        pack, chosen, cv, head = build_pack(counts, starts, y, groups, x, held)
        suffix = "" if held is None else f"-{key}"
        path = DATA / "knowledge" / f"{NAME}-split{args.seed}{suffix}.npz"
        meta = {
            "teacher": NAME,
            "revision": REVISION,
            "split_seed": args.seed,
            "held_out": held,
            "chosen": chosen,
            "classes": CLASSES,
            "git_commit": commit,
        }
        size = save_pack(path, pack, meta)
        r = {
            "path": str(path.relative_to(DATA)),
            "windows": len(pack["label"]),
            "chosen": chosen,
            "cv": cv,
            "soft_oof": soft_stats(pack["logits"], pack["label"]),
            "soft_seen": soft_stats(pack["logits_seen"], pack["label"]),
            "test": test_metrics(head, x_test, y_test, held),
            "bytes": {
                "file": size,
                "windows_raw": int(pack["x"].nbytes),
                "logits_raw": int(pack["logits"].nbytes),
            },
            "fit_s": round(time.perf_counter() - t0, 1),
        }
        res.put("packs", key, r)
        oof, seen = r["soft_oof"], r["soft_seen"]
        _log(
            f"{key}：{r['windows']} 個窗口，{size / 2**20:.2f} MB；老師 {chosen}；"
            f"軟標籤 F1 {oof['f1']}（看過 {seen['f1']}），不確定的比例 {oof['uncertain']}"
            f"（看過 {seen['uncertain']}）；測試 {_short(r['test'])}；{r['fit_s']} 秒"
        )
    _log(f"全部完成，結果在 {res.path}")
    return 0


def _short(t: dict) -> str:
    if "held_out_detection" in t:
        return f"沒看過的攻擊抓到 {t['held_out_detection']}，誤報率 {t['false_positive_rate']}"
    return f"F1 {t['f1']}，誤報率 {t['false_positive_rate']}"


if __name__ == "__main__":
    sys.exit(main())
