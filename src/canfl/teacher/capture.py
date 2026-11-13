"""2.2-11 文獻對照：整段錄製逐條打分（D40）。

Moriano JISA 2026、Koltai 2026、Blevins 2021 都拿整段攻擊錄製當測試，不是我們的塊切分。
這裡把一段錄製切成不重疊的 128 條窗口（最後不滿一個窗口時，再補一個貼齊結尾的窗口），
用老師打每條報文的分數，再拼回整段，之後照各篇的規則（窗口長度、標籤、AUC 怎麼算）在筆電上算。

要用這種評估，老師只能用正常錄製（ambient）訓練：主力老師的訓練組含攻擊錄製裡沒有注入的塊（D37）。
"""

import numpy as np

WIN_DT = [("seg", "i4"), ("start", "i8")]

# 要打分的錄製：偽裝版 13 個（Moriano）、注入版 16 個（Blevins；不含 Accelerator，它沒有注入報文）
WHICH = ("masq", "inj", "attacks", "accelerator")


def tile(n: int, size: int) -> np.ndarray:
    """長度 n 的片段切成不重疊的窗口起點；最後剩下不滿一個窗口時，再加一個貼齊結尾的窗口。"""
    if n < size:
        return np.zeros(0, np.int64)
    starts = list(range(0, n - size + 1, size))
    if starts[-1] + size < n:
        starts.append(n - size)
    return np.array(starts, np.int64)


def assemble(n: int, starts: np.ndarray, msg: np.ndarray) -> np.ndarray:
    """每個窗口每條報文的分數 [窗口數, size] 拼回整段 [n]；重疊的部分用前面那個窗口的。"""
    out = np.full(n, np.nan, np.float32)
    for st, row in zip(starts[::-1], msg[::-1], strict=True):
        out[st : st + len(row)] = row
    return out


def select(segs, which: str) -> list[int]:
    """挑出要整段打分的片段索引。"""
    if which not in WHICH:
        raise ValueError(f"which 要是 {WHICH} 之一")
    out = []
    for i, s in enumerate(segs):
        if s.kind == "normal":
            continue
        masq = s.kind.startswith("masq_")
        if which == "masq" and masq:
            out.append(i)
        elif which == "inj" and not masq and s.kind != "accelerator":
            out.append(i)
        elif which == "attacks" and s.kind != "accelerator":
            out.append(i)
        elif which == "accelerator" and s.kind == "accelerator":
            out.append(i)
    return out


def windows(seg: int, n: int, size: int) -> np.ndarray:
    starts = tile(n, size)
    w = np.zeros(len(starts), dtype=WIN_DT)
    w["seg"], w["start"] = seg, starts
    return w
