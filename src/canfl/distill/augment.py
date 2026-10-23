"""S12b 擾動窗口：在公開的正常窗口上人工讓某個通道變多，讓老師打分數（D24）。

用法：uv run python -m canfl.distill.augment [--seed 0]

- 每個公開的正常老師窗口（512 格）做 2 個擾動：挑一個通道，從第 320–500 格之間的某格開始到窗口
  結束，每格多加 Poisson(λ) 則，λ 在 3–8 之間；「總數」通道也加同樣的數量。最後 64 格一定有擾動，
  照 D17 算是攻擊。
- 不用 043f、0316（gear、RPM 偽造的 ID），不然學生等於看過 gear、RPM，零日就不成立；
  也不用未知 ID 和總數。
- 擾動過的窗口用 MOMENT 重新抽每通道特徵，給 S11 的老師（全部、拿掉 gear、拿掉 RPM）打分數。
  老師的分類頭照 S11 挑到的超參數，在同樣的公開資料上重訓。
- 輸出 ~/data/can-fl/knowledge/aug-split0.npz：擾動窗口的最後 64 格、來源窗口的起點、擾動的通道、
  起點、λ，以及每個老師的 logits。老師對擾動窗口的判斷寫進 outputs/s12b-results.json。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import TARGET_BINS, TEACHER_BINS, load_split
from canfl.distill.pack import attack_prob, test_metrics
from canfl.results import Results
from canfl.results import log as _log
from canfl.teacher.heads import ChannelHead
from canfl.teacher.moment import BATCH, REVISION, encode_per_channel, load_moment
from canfl.teacher.probe import _moment_features, windows_with_groups

FORBIDDEN = ("316", "43f", "unknown", "total")
PER_WINDOW = 2
START_RANGE = (320, 500)
RATE_RANGE = (3.0, 8.0)
TEACHERS = (None, "gear", "rpm")


def teacher_key(held) -> str:
    return "main" if held is None else f"x1-{held}"


def allowed_channels(names: list) -> np.ndarray:
    return np.array([i for i, n in enumerate(names) if n not in FORBIDDEN])


def inject(window: np.ndarray, channel: int, start: int, extra: np.ndarray, total: int):
    """window：[512, 通道]。回傳一份新的：從 start 起，channel 和總數每格多加 extra 則。"""
    w = window.astype(np.int32)
    w[start:, channel] += extra
    w[start:, total] += extra
    return w


def make_augmented(counts, starts, channels, total: int, rng, n_per: int = PER_WINDOW) -> dict:
    """每個起點的窗口做 n_per 個擾動。回傳 windows [M, 512, 通道] 和每個擾動的設定。"""
    out = {k: [] for k in ("windows", "base_starts", "channel", "start", "rate")}
    for s in starts:
        window = counts[s : s + TEACHER_BINS]
        for _ in range(n_per):
            c = int(rng.choice(channels))
            st = int(rng.integers(START_RANGE[0], START_RANGE[1] + 1))
            rate = float(rng.uniform(*RATE_RANGE))
            extra = rng.poisson(rate, size=TEACHER_BINS - st)
            out["windows"].append(inject(window, c, st, extra, total))
            for k, v in (("base_starts", s), ("channel", c), ("start", st), ("rate", rate)):
                out[k].append(v)
    res = {k: np.array(v) for k, v in out.items()}
    res["windows"] = np.clip(res["windows"], 0, np.iinfo(np.uint16).max).astype(np.uint16)
    res["rate"] = res["rate"].astype(np.float32)
    return res


@torch.no_grad()
def encode_array(model, windows: np.ndarray) -> np.ndarray:
    """跟 moment.encode_windows 一樣，但輸入是已經切好的窗口 [M, 512, 通道]。"""
    out = []
    for i in range(0, len(windows), BATCH):
        x = torch.from_numpy(windows[i : i + BATCH].astype(np.float32)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(encode_per_channel(model, x).cpu())
    return torch.cat(out).numpy()


def judge(p: np.ndarray, aug: dict) -> dict:
    """老師把擾動窗口判成攻擊的比例：全部、依 λ、依最後 64 格裡擾動了幾格。"""
    inside = np.minimum(TEACHER_BINS - aug["start"], TARGET_BINS)
    r = {"attack_share": round(float((p > 0.5).mean()), 4), "mean_prob": round(float(p.mean()), 4)}
    for name, values, edges in (
        ("by_rate", aug["rate"], (3, 4.5, 6, 8.01)),
        ("by_bins_in_last_64", inside, (12, 24, 48, 64, 65)),
    ):
        r[name] = {}
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (values >= lo) & (values < hi)
            r[name][f"{lo:g}-{hi:g}"] = round(float((p[m] > 0.5).mean()), 4) if m.any() else None
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    meta, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta["segments"]]
    names = meta["channels"]
    feat_dir = DATA / "features" / f"moment-{REVISION[:8]}-split{args.seed}"
    data = {}
    for part in ("public", "test"):
        starts, y, _ = windows_with_groups(blocks, part, injected, attacks)
        x = _moment_features(feat_dir / f"{part}-per-channel.npz", counts, starts, per_channel=True)
        data[part] = (starts, y, x)
    starts, y, x = data["public"]
    _, y_test, x_test = data["test"]

    rng = np.random.default_rng(args.seed)
    aug = make_augmented(counts, starts[y == 0], allowed_channels(names), names.index("total"), rng)
    _log(f"{len(aug['windows'])} 個擾動窗口，用 MOMENT 抽特徵")
    t0 = time.perf_counter()
    model = load_moment()
    feats = encode_array(model, aug["windows"])
    del model
    torch.cuda.empty_cache()
    _log(f"  完成，{time.perf_counter() - t0:.0f} 秒")

    s11 = json.loads((DATA / "outputs" / "s11-results.json").read_text(encoding="utf-8"))
    config = {
        "split_seed": args.seed,
        "per_window": PER_WINDOW,
        "start_range": list(START_RANGE),
        "rate_range": list(RATE_RANGE),
        "forbidden": list(FORBIDDEN),
        "version": 1,
    }
    res = Results(DATA / "outputs" / "s12b-results.json", config)
    out = {
        "x": aug["windows"][:, TEACHER_BINS - TARGET_BINS :],
        "base_starts": aug["base_starts"],
        "channel": aug["channel"].astype(np.int16),
        "start": aug["start"].astype(np.int16),
        "rate": aug["rate"],
    }
    for held in TEACHERS:
        key = teacher_key(held)
        keep = np.ones(len(y), bool) if held is None else y != CLASSES.index(held)
        chosen = s11["packs"][key]["chosen"]
        head = ChannelHead(2, n_channels=counts.shape[1], **chosen).fit(
            x[keep], (y[keep] != 0).astype(np.int64)
        )
        logits = head.predict_logits(feats).astype(np.float32)
        out[f"logits_{key}"] = logits
        r = {
            "teacher": chosen,
            "judge": judge(attack_prob(logits), aug),
            "test": test_metrics(head, x_test, y_test, held),
        }
        res.put("teachers", key, r)
        test = r["test"].get("held_out_detection", r["test"].get("f1"))
        _log(
            f"老師 {key}：擾動窗口判成攻擊 {r['judge']['attack_share']}，"
            f"依 λ {r['judge']['by_rate']}；測試 {test}"
        )
    path = DATA / "knowledge" / f"aug-split{args.seed}.npz"
    np.savez_compressed(path, **out)
    res.put(
        "augment",
        "file",
        {
            "path": str(path.relative_to(DATA)),
            "windows": len(out["x"]),
            "bytes": path.stat().st_size,
        },
    )
    _log(f"全部完成，擾動窗口在 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
