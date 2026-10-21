"""每 10 ms 一格，每個 CAN ID 一個通道記訊息數，另加未知 ID、總訊息數兩個通道（D06）。"""

import numpy as np

from canfl.data.car_hacking import Messages

BIN_S = 0.01
N_IDS = 1 << 11  # Car-Hacking 都是 11 位元的 CAN ID


def channel_names(vocab: list[int]) -> list[str]:
    return [f"{i:03x}" for i in vocab] + ["unknown", "total"]


def to_bins(
    msgs: Messages, vocab: list[int], bin_s: float = BIN_S
) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (counts, injected)，第一格從這段的第一筆訊息開始。

    counts：[格數, len(vocab) + 2]，最後兩個通道是未知 ID 和總訊息數。
    injected：[格數]，每格裡注入訊息的數量，標註用。
    """
    b = ((msgs.ts - msgs.ts[0]) / bin_s).astype(np.int64)
    n_bins = int(b[-1]) + 1
    n_ch = len(vocab) + 2
    lut = np.full(N_IDS, len(vocab), np.int64)  # 不在 vocab 裡的都算未知
    lut[vocab] = np.arange(len(vocab))
    ch = lut[msgs.can_id]
    counts = np.bincount(b * n_ch + ch, minlength=n_bins * n_ch).reshape(n_bins, n_ch)
    counts[:, -1] = counts[:, :-1].sum(axis=1)
    injected = np.bincount(b, weights=msgs.injected, minlength=n_bins)
    return counts.astype(np.uint16), injected.astype(np.uint16)


def windows(
    injected: np.ndarray, length: int, stride: int, label_bins: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """切窗口，回傳每個窗口的起點，和標註範圍裡的注入訊息數。

    標註範圍預設是整個窗口；給 label_bins 時只看窗口最後 label_bins 格。
    """
    label_bins = length if label_bins is None else label_bins
    starts = np.arange(0, len(injected) - length + 1, stride)
    cum = np.concatenate([[0], np.cumsum(injected, dtype=np.int64)])
    ends = starts + length
    return starts, cum[ends] - cum[ends - label_bins]
