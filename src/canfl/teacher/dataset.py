"""2.2 老師用的 Car-Hacking 資料：片段、60 秒塊的切分、128 條窗口。

1.1 做好之前的替身（D33）。切分照 1.1-3 的規則：每個片段切成 60 秒一塊，各自照比例隨機分給
公開／驗證／本地／測試＝15／5／60／20（D18 的做法加驗證組），種子 0。老師只用公開組的正常窗口
訓練、驗證組挑設定；測試組只拿來評估。1.1 定稿的切分如果跟這裡不同，老師要重練。

還沒做 1.1-1「截掉攻擊後的空白」（要 Verma 2024 給的時間點）。
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from canfl.teacher import poc_frames
from canfl.teacher.text import WINDOW, Frames, lines, same_id_gaps_ms

BLOCK_S = 60.0
MAX_GAP_S = 1.0  # 相鄰兩條隔超過 1 秒就當成不同次錄製（POC 的 split_at_gaps）
RATIOS = {"public": 0.15, "val": 0.05, "test": 0.20}  # 其餘是本地
LABELS = {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4}  # docs/interfaces.md 第 0 節


@dataclass
class Segment:
    name: str
    kind: str  # 從哪個檔來：normal、dos、fuzzy、gear、rpm
    frames: Frames
    gaps: np.ndarray  # 同一個 ID 的間隔（毫秒），在這個片段裡算
    group: str = ""  # 同一個 group 的片段用同一組塊的分配（ROAD 的注入版和偽裝版，D31）


def _cached_frames(raw_dir: Path, kind: str, cache: Path | None) -> Frames:
    if cache is not None:
        p = cache / f"{kind}.npz"
        if p.exists():
            z = np.load(p)
            return Frames(z["ts"], z["can_id"], z["dlc"], z["data"], z["injected"])
    f = poc_frames.read(raw_dir, kind)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(p, ts=f.ts, can_id=f.can_id, dlc=f.dlc, data=f.data, injected=f.injected)
    return f


def load_segments(raw_dir: Path, cache: Path | None = None) -> list[Segment]:
    """讀 5 個檔，在空檔處切開；四個攻擊檔共用的結尾只留一份（POC 的 load_segments）。"""
    segs: list[Segment] = []
    for kind in poc_frames.FILES:
        f = _cached_frames(Path(raw_dir), kind, cache)
        cuts = (np.nonzero(np.diff(f.ts) > MAX_GAP_S)[0] + 1).tolist()
        bounds = [0, *cuts, len(f)]
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            part = f[a:b]
            dup = any(
                len(s.frames) == len(part)
                and np.array_equal(s.frames.ts, part.ts)
                and np.array_equal(s.frames.can_id, part.can_id)
                for s in segs
            )
            if dup:
                continue
            gaps = same_id_gaps_ms(part.ts, part.can_id)
            segs.append(Segment(f"{kind}-{i}", kind, part, gaps))
    return segs


def make_blocks(segs: list[Segment], seed: int = 0) -> list[dict]:
    """每個片段各自切 60 秒塊、各自照比例隨機分配。回傳每塊的報文範圍和分到哪一組。"""
    rng = np.random.default_rng(seed)
    blocks = []
    shared: dict[str, np.ndarray] = {}
    for si, s in enumerate(segs):
        t = s.frames.ts - s.frames.ts[0]
        idx = np.floor(t / BLOCK_S).astype(np.int64)
        n = int(idx[-1]) + 1
        if s.group and s.group in shared:
            prev = shared[s.group]  # 配對的片段：第 k 塊跟另一個版本放同一邊
            parts = np.concatenate([prev, np.full(max(0, n - len(prev)), "local")])[:n]
        else:
            counts = {k: round(n * r) for k, r in RATIOS.items()}
            parts = []
            for k in ("public", "val", "test"):
                parts += [k] * counts[k]
            parts += ["local"] * (n - len(parts))
            parts = np.array(parts)[rng.permutation(n)]
            if s.group:
                shared[s.group] = parts
        starts = np.searchsorted(idx, np.arange(n), side="left")
        ends = np.searchsorted(idx, np.arange(n), side="right")
        for b in range(n):
            if ends[b] > starts[b]:
                blocks.append(
                    {"seg": si, "start": int(starts[b]), "end": int(ends[b]), "part": str(parts[b])}
                )
    return blocks


def make_windows(
    segs: list[Segment], blocks: list[dict], size: int = WINDOW, labels: dict | None = None
) -> np.ndarray:
    """每塊從開頭切不重疊的窗口，整個窗口都在塊裡面。標籤：有任何注入報文就是該檔的攻擊。"""
    dt = [("seg", "i4"), ("start", "i8"), ("part", "U6"), ("label", "i1"), ("n_inj", "i2")]
    rows = []
    for b in blocks:
        s = segs[b["seg"]]
        inj = s.frames.injected
        for st in range(b["start"], b["end"] - size + 1, size):
            k = int(inj[st : st + size].sum())
            label = (labels or LABELS)[s.kind] if k else 0
            rows.append((b["seg"], st, b["part"], label, k))
    return np.array(rows, dtype=dt)


def window_lines(
    segs: list[Segment], seg: int, start: int, size: int = WINDOW, decimals=0, fields="ibg"
):
    s = segs[seg]
    return lines(s.frames, s.gaps, decimals, idx=np.arange(start, start + size), fields=fields)


def window_frames(segs: list[Segment], seg: int, start: int, size: int = WINDOW) -> Frames:
    return segs[seg].frames[start : start + size]


def summary(segs: list[Segment], blocks: list[dict], wins: np.ndarray, labels=None) -> dict:
    out = {"segments": [(s.name, len(s.frames)) for s in segs], "blocks": {}, "windows": {}}
    for p in ("public", "val", "local", "test"):
        out["blocks"][p] = sum(b["part"] == p for b in blocks)
        w = wins[wins["part"] == p]
        out["windows"][p] = {
            name: int((w["label"] == lab).sum()) for name, lab in (labels or LABELS).items()
        }
    return out


def save_summary(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
