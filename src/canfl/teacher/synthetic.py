"""2.2-19：在正常窗口裡人工改一條報文，給挑窗口分數算法用（事前登記：
docs/steps/2.2-19-teacher-supplementary.md）。

冷卻液攻擊只在測試集，不能拿它挑設定，所以在開發集的正常窗口裡做同一類的假攻擊：
窗口裡挑一條「某種頻率」的報文，把其中一個位元組改成 0xFF。只挑公開組正常資料裡
這個 ID 的這個位元組從來沒出現過 0xFF 的位置，所以改完一定是沒看過的值。

- low：這個 ID 在公開組正常資料裡每秒 ≤ 20 次（冷卻液那類低頻報文）
- high：每秒 ≥ 50 次（速度表那類高頻報文，當對照）

只用 numpy。統計只看公開組正常窗口（老師訓練用的資料），不看開發、校準、測試集。
"""

from dataclasses import dataclass

import numpy as np

from canfl.teacher.screen import is_filler
from canfl.teacher.text import Frames

FF = 0xFF
RATES = {"low": (0.0, 20.0), "high": (50.0, np.inf)}


@dataclass
class Stats:
    rate: dict[int, float]  # 每個 ID 每秒幾次
    ff_seen: dict[int, np.ndarray]  # 每個 ID 的 8 個位元組有沒有出現過 0xFF


def public_stats(frames: list[Frames]) -> Stats:
    """公開組正常窗口（每個窗口的 Frames）：每個 ID 的頻率、每個位元組出現過 0xFF 沒有。"""
    seconds = sum(float(f.ts[-1] - f.ts[0]) * len(f) / max(len(f) - 1, 1) for f in frames)
    ids = np.concatenate([f.can_id for f in frames]).astype(np.int64)
    data = np.concatenate([f.data for f in frames])
    dlc = np.concatenate([f.dlc for f in frames]).astype(np.int64)
    valid = np.arange(8) < dlc[:, None]
    hit = (data == FF) & valid
    rate, ff = {}, {}
    for i in np.unique(ids):
        m = ids == i
        rate[int(i)] = float(m.sum() / seconds)
        ff[int(i)] = hit[m].any(axis=0)
    return Stats(rate, ff)


def choose(frames: Frames, stats: Stats, kind: str, rng: np.random.Generator):
    """在一個窗口裡挑 (第幾條報文, 第幾個位元組)；沒有可以改的就回傳 None。"""
    lo, hi = RATES[kind]
    filler = is_filler(frames.can_id, frames.data)
    cand = []
    for k, (i, n) in enumerate(zip(frames.can_id.astype(int), frames.dlc.astype(int), strict=True)):
        r = stats.rate.get(i)
        if r is None or filler[k] or not (lo <= r <= hi):
            continue
        ok = [b for b in range(n) if not stats.ff_seen[i][b] and frames.data[k, b] != FF]
        if ok:
            cand.append((k, ok))
    if not cand:
        return None
    k, ok = cand[int(rng.integers(len(cand)))]
    return k, ok[int(rng.integers(len(ok)))]


def tamper(frames: Frames, pos: int, byte: int) -> Frames:
    """複製一份，把第 pos 條報文的第 byte 個位元組改成 0xFF（ID、DLC、時間都不動）。"""
    data = frames.data.copy()
    data[pos, byte] = FF
    return Frames(frames.ts, frames.can_id, frames.dlc, data, frames.injected)


def plan(base: list[Frames], stats: Stats, kind: str, seed: int) -> list[tuple[int, int, int]]:
    """對每個基底窗口挑一個改法：(基底窗口的位置, 報文, 位元組)；挑不到的窗口跳過。"""
    rng = np.random.default_rng(seed)
    out = []
    for w, f in enumerate(base):
        c = choose(f, stats, kind, rng)
        if c is not None:
            out.append((w, *c))
    return out
