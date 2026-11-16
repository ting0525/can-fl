"""老師共用的資料結構：片段、塊、128 條窗口。

ROAD 的讀檔和切分（v1、v2）在 `road.py`，這裡只放兩種切分都用到的部分。原本也是 Car-Hacking
的讀檔和切分（D33 的替身），D44 拿掉 Car-Hacking 後只留共用的部分；舊版在 git tag
`archive/poc-car-hacking`。

v1 的規則（D37，`road.py` 照用）：每個片段切成 60 秒一塊，各自照比例隨機分給
公開／驗證／本地／測試＝15／5／60／20（D18 的做法加驗證組），種子 0。
"""

from dataclasses import dataclass

import numpy as np

from canfl.teacher.text import WINDOW, Frames, lines

BLOCK_S = 60.0
MAX_GAP_S = 1.0  # 相鄰兩條隔超過 1 秒就當成不同次錄製
RATIOS = {"public": 0.15, "val": 0.05, "test": 0.20}  # 其餘是本地


@dataclass
class Segment:
    name: str
    kind: str  # 哪一種錄製：normal，或攻擊的種類
    frames: Frames
    gaps: np.ndarray  # 同一個 ID 的間隔（毫秒），在這個片段裡算
    group: str = ""  # 同一個 group 的片段用同一組塊的分配（ROAD 的注入版和偽裝版，D31）


def make_windows(segs: list[Segment], blocks: list[dict], size: int, labels: dict) -> np.ndarray:
    """每塊從開頭切不重疊的窗口，整個窗口都在塊裡面。標籤：有任何注入報文就是該錄製的攻擊。"""
    dt = [("seg", "i4"), ("start", "i8"), ("part", "U6"), ("label", "i1"), ("n_inj", "i2")]
    rows = []
    for b in blocks:
        s = segs[b["seg"]]
        inj = s.frames.injected
        for st in range(b["start"], b["end"] - size + 1, size):
            k = int(inj[st : st + size].sum())
            label = labels[s.kind] if k else 0
            rows.append((b["seg"], st, b["part"], label, k))
    return np.array(rows, dtype=dt)


def window_lines(
    segs: list[Segment], seg: int, start: int, size: int = WINDOW, decimals=0, fields="ibg"
):
    s = segs[seg]
    return lines(s.frames, s.gaps, decimals, idx=np.arange(start, start + size), fields=fields)


def window_frames(segs: list[Segment], seg: int, start: int, size: int = WINDOW) -> Frames:
    return segs[seg].frames[start : start + size]


def summary(segs: list[Segment], blocks: list[dict], wins: np.ndarray, labels: dict) -> dict:
    out = {"segments": [(s.name, len(s.frames)) for s in segs], "blocks": {}, "windows": {}}
    for p in ("public", "val", "local", "test"):
        out["blocks"][p] = sum(b["part"] == p for b in blocks)
        w = wins[wins["part"] == p]
        out["windows"][p] = {name: int((w["label"] == lab).sum()) for name, lab in labels.items()}
    return out
