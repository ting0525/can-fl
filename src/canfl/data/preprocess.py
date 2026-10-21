"""Car-Hacking 前處理：切成每 10 ms 一格的訊息數，存起來給之後的步驟用。

用法：uv run python -m canfl.data.preprocess [--raw 目錄] [--out 目錄]

輸出（預設在 ~/data/can-fl/processed/car-hacking-10ms/）：
  bins.npz   counts [總格數, 通道數]、injected [總格數]，各片段依序接在一起
  meta.json  通道名稱、各片段的位置和統計、窗口統計、程式版本
窗口不另外存，要用時從 bins 用 canfl.data.bins.windows 切。
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import canfl
from canfl.data.bins import BIN_S, channel_names, to_bins, windows
from canfl.data.car_hacking import Segment, load_segments

DATA = Path.home() / "data" / "can-fl"
# 統計用的窗口設定：名稱、窗口格數、標註看最後幾格。窗口不重疊
WINDOW_STATS = [
    ("teacher-512", 512, 512),
    ("teacher-512-last64", 512, 64),
    ("student-64", 64, 64),
]
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA / "raw" / "car-hacking")
    ap.add_argument("--out", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    args = ap.parse_args(argv)

    segments = load_segments(args.raw)
    # 通道用正常行駛檔裡出現過的 ID，等於假設車廠知道這台車有哪些 ID。
    # 只在攻擊時出現的 ID（DoS 的 0000、Fuzzy 的隨機 ID 和它引發的回應）都算未知
    normal = next(s for s in segments if s.name == "normal-0")
    vocab = np.unique(normal.msgs.can_id).tolist()

    counts, injected, seg_meta = [], [], []
    for s in segments:
        c, inj = to_bins(s.msgs, vocab)
        seg_meta.append(_segment_meta(s, vocab, sum(len(x) for x in counts), inj))
        counts.append(c)
        injected.append(inj)

    meta = {
        "canfl": canfl.__version__,
        "git_commit": _git_commit(),
        "bin_s": BIN_S,
        "channels": channel_names(vocab),
        "segments": seg_meta,
        "window_stats": _window_totals(seg_meta),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "bins.npz", counts=np.concatenate(counts), injected=np.concatenate(injected)
    )
    (args.out / "meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _print_report(meta)
    print(f"\n輸出在 {args.out}")
    return 0


def load_processed(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """讀 main 的輸出，回傳 (meta, counts, injected)。"""
    meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
    with np.load(Path(path) / "bins.npz") as z:
        return meta, z["counts"], z["injected"]


def _segment_meta(s: Segment, vocab: list[int], offset: int, inj: np.ndarray) -> dict:
    ids = set(np.unique(s.msgs.can_id).tolist())
    normal_ids = set(np.unique(s.msgs.can_id[~s.msgs.injected]).tolist())
    stats = {}
    for name, length, label_bins in WINDOW_STATS:
        _, n_inj = windows(inj, length, length, label_bins)
        stats[name] = {"windows": len(n_inj), "attack": int((n_inj > 0).sum())}
    return {
        "name": s.name,
        "attack": s.attack,
        "sources": s.sources,
        "start_ts": float(s.msgs.ts[0]),
        "duration_s": round(float(s.msgs.ts[-1] - s.msgs.ts[0]), 3),
        "messages": len(s.msgs),
        "injected": int(s.msgs.injected.sum()),
        "bin_offset": offset,
        "bins": len(inj),
        # 正常訊息裡有、卻不在通道清單的 ID，以及通道清單裡這段沒出現的 ID
        "unknown_normal_ids": [f"{i:03x}" for i in sorted(normal_ids - set(vocab))],
        "missing_vocab_ids": [f"{i:03x}" for i in vocab if i not in ids],
        "windows": stats,
    }


def _window_totals(seg_meta: list[dict]) -> dict:
    totals = {}
    for name, _, _ in WINDOW_STATS:
        t = dict.fromkeys(CLASSES, 0)
        for s in seg_meta:
            w = s["windows"][name]
            t["normal"] += w["windows"] - w["attack"]
            if w["attack"]:
                t[s["attack"]] += w["attack"]
        totals[name] = t
    return totals


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _print_report(meta: dict) -> None:
    print(f"通道 {len(meta['channels'])} 個：{' '.join(meta['channels'])}\n")
    names = [n for n, _, _ in WINDOW_STATS]
    print("| 片段 | 種類 | 秒數 | 訊息數 | 注入 | " + " | ".join(names) + " |")
    print("|---" * (5 + len(names)) + "|")
    for s in meta["segments"]:
        ws = [s["windows"][n] for n in names]
        w = " | ".join(f"{x['windows']}（攻擊 {x['attack']}）" for x in ws)
        print(
            f"| {s['name']} | {s['attack']} | {s['duration_s']:.1f} | {s['messages']:,} "
            f"| {s['injected']:,} | {w} |"
        )
    print("\n各類窗口數（不重疊）：")
    print("| 窗口 | " + " | ".join(CLASSES) + " |")
    print("|---" * (1 + len(CLASSES)) + "|")
    for name, t in meta["window_stats"].items():
        print(f"| {name} | " + " | ".join(str(t[c]) for c in CLASSES) + " |")
    print("\n片段備註：")
    for s in meta["segments"]:
        print(
            f"- {s['name']}：來源 {', '.join(s['sources'])}；"
            f"正常訊息裡的未知 ID {s['unknown_normal_ids'] or '無'}；"
            f"沒出現的通道 ID {s['missing_vocab_ids'] or '無'}"
        )


if __name__ == "__main__":
    sys.exit(main())
