"""S12b 補充：老師（T2）抓到沒看過的攻擊時，是靠哪個通道判斷的。

用法：uv run python -m canfl.teacher.attribution [--seed 0]

T2 每個通道各算一個攻擊分數（攻擊 logit 減正常 logit），再對通道取最大（lse 或 max）。這裡用
拿掉 gear、拿掉 RPM 的老師（S11 挑到的超參數，在公開資料上重訓），看測試集裡：

- 每種窗口分數最高的通道是哪些；
- 被偽造的通道（043f、0316）在 29 個通道裡排第幾；
- 拿掉被偽造的通道之後，其他通道的最高分數，跟正常窗口比。

結果寫進 ~/data/can-fl/outputs/s12b-results.json 的 attribution 區。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import load_split
from canfl.results import Results
from canfl.results import log as _log
from canfl.teacher.heads import ChannelHead
from canfl.teacher.moment import REVISION
from canfl.teacher.probe import _moment_features, windows_with_groups

FORGED = {"gear": "43f", "rpm": "316"}


@torch.no_grad()
def channel_scores(head: ChannelHead, x: np.ndarray) -> np.ndarray:
    """每個窗口、每個通道的攻擊分數（攻擊 logit − 正常 logit），回傳 [窗口, 通道]。"""
    dev = next(head.net.parameters()).device
    z = torch.tensor((x - head.mean) / head.scale, device=dev).float()
    s = head.net.score(z.view(len(z), head.n_channels, -1)).cpu().numpy()
    return s[:, :, 1] - s[:, :, 0]


def summarize(scores: np.ndarray, y: np.ndarray, names: list, held: str) -> dict:
    k, target = CLASSES.index(held), names.index(FORGED[held])
    att, normal = scores[y == k], scores[y == 0]
    rank = (att > att[:, [target]]).sum(axis=1)

    def top(s):
        return Counter(names[i] for i in s.argmax(axis=1)).most_common(8)

    return {
        "top_channels_attack": top(att),
        "top_channels_normal": top(normal),
        "forged_channel": FORGED[held],
        "forged_rank_median": float(np.median(rank)),
        "forged_top_share": round(float((rank == 0).mean()), 4),
        "others_max_median_attack": round(float(np.median(np.delete(att, target, 1).max(1))), 3),
        "others_max_median_normal": round(float(np.median(np.delete(normal, target, 1).max(1))), 3),
        "windows": int(len(att)),
    }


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
        data[part] = (y, x)
    s11 = json.loads((DATA / "outputs" / "s11-results.json").read_text(encoding="utf-8"))
    path = DATA / "outputs" / "s12b-results.json"
    res = Results(path, json.loads(path.read_text(encoding="utf-8"))["config"])
    for held in FORGED:
        y, x = data["public"]
        keep = y != CLASSES.index(held)
        chosen = s11["packs"][f"x1-{held}"]["chosen"]
        head = ChannelHead(2, n_channels=counts.shape[1], **chosen).fit(
            x[keep], (y[keep] != 0).astype(np.int64)
        )
        y_test, x_test = data["test"]
        r = summarize(channel_scores(head, x_test), y_test, names, held)
        res.put("attribution", held, r)
        _log(
            f"沒看過 {held}：被偽造的 {r['forged_channel']} 排第一 {r['forged_top_share']}，"
            f"名次中位數 {r['forged_rank_median']:.0f}；其他通道最高分 "
            f"{r['others_max_median_attack']}（正常 {r['others_max_median_normal']}）"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
