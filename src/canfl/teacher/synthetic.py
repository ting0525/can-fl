"""2.2-19：在正常窗口裡人工改一條報文，給挑窗口分數算法用（事前登記：
docs/steps/2.2-19-teacher-supplementary.md）。

冷卻液攻擊只在測試集，不能拿它挑設定，所以在開發集的正常窗口裡做同一類的假攻擊：
窗口裡挑一條「某種頻率」的報文，把其中一個位元組改成 0xFF。只挑公開組正常資料裡
這個 ID 的這個位元組從來沒出現過 0xFF 的位置，所以改完一定是沒看過的值。

- low：這個 ID 在公開組正常資料裡每秒 ≤ 20 次（冷卻液那類低頻報文）
- high：每秒 ≥ 50 次（速度表那類高頻報文，當對照）
- ins（2.2-20）：低頻 ID 多插一條重播的報文（內容正常、時間不對），模仿冷卻液的注入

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


# ---------- 2.2-20：多插一條（模仿冷卻液的注入：內容正常，出現的時間不對） ----------


def choose_insert(frames: Frames, stats: Stats, rng: np.random.Generator):
    """挑一條低頻（每秒 ≤ 20 次）、不是填充、也不是最後一條的報文 src，再在 src 之後均勻挑一個
    插入位置 at（src+1～最後一條）。回傳 (src, at)；沒有可以挑的就回傳 None。"""
    lo, hi = RATES["low"]
    filler = is_filler(frames.can_id, frames.data)
    n = len(frames)
    cand = []
    for k in range(n - 1):
        r = stats.rate.get(int(frames.can_id[k]))
        if r is not None and lo <= r <= hi and not filler[k]:
            cand.append(k)
    if not cand:
        return None
    src = cand[int(rng.integers(len(cand)))]
    return src, int(rng.integers(src + 1, n))


def insert(frames: Frames, gaps: np.ndarray, src: int, at: int) -> tuple[Frames, np.ndarray]:
    """在第 at 條的位置多插一條跟第 src 條同 ID 的報文。

    窗口長度不變：後面的往後移一條，最後一條丟掉。

    - 內容：重播這個 ID 在 at 之前最近的一條（ID、DLC、位元組都照抄），所以只有「時間」不對。
    - 時間：原本第 at-1、at 條的中間。
    - 同 ID 間隔（毫秒）：插入的那條、窗口裡同 ID 的下一條照新時間重算，其他照原本（整段算的）。
    """
    n = len(frames)
    cid = frames.can_id[src]
    prev = max(k for k in range(at) if frames.can_id[k] == cid)  # 至少是 src
    t_new = (frames.ts[at - 1] + frames.ts[at]) / 2
    order = [*range(at), prev, *range(at, n - 1)]
    ts = frames.ts[order].copy()
    ts[at] = t_new
    injected = frames.injected[order].copy()
    injected[at] = True
    out = Frames(ts, frames.can_id[order], frames.dlc[order], frames.data[order].copy(), injected)
    g = np.asarray(gaps, float)[order].copy()
    g[at] = (t_new - frames.ts[prev]) * 1000.0
    nxt = np.flatnonzero(out.can_id[at + 1 :] == cid)
    if len(nxt):
        k = at + 1 + int(nxt[0])
        g[k] = (ts[k] - t_new) * 1000.0
    return out, g


def plan_insert(base: list[Frames], stats: Stats, seed: int) -> list[tuple[int, int, int]]:
    """對每個基底窗口挑一個插法：(基底窗口的位置, src, at)；挑不到的窗口跳過。"""
    rng = np.random.default_rng(seed)
    out = []
    for w, f in enumerate(base):
        c = choose_insert(f, stats, rng)
        if c is not None:
            out.append((w, *c))
    return out
