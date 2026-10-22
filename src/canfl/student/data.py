"""學生的資料：64 格的窗口（D17），排成 [窗口, 64 格, 通道] 的訊息數。

- 本地：各車在 IID／Non-IID、100%／10%／1% 下的資料，64 格、不重疊（跟 S5 的統計一樣）。
- 公開、測試：老師窗口的最後 64 格，跟老師判斷同一段時間，指標可以直接跟 S7 比。
"""

import numpy as np

from canfl.data.split import N_CARS, TARGET_BINS, TEACHER_BINS, make_windows, select

STUDENT_BINS = TARGET_BINS


def local_windows(blocks, injected, attacks, setting: str, car: int, fraction: float) -> tuple:
    """一台車的本地窗口。回傳 (起點, 類別)。"""
    ranges = select(blocks, "local", setting, car, fraction)
    return make_windows(ranges, injected, attacks, STUDENT_BINS)


def pooled_local(blocks, injected, attacks, setting: str, fraction: float) -> tuple:
    """5 台車的本地窗口合在一起（集中式），跟 FL 時全部客戶端加起來是同一批資料。
    回傳 (起點, 類別, 來自哪台車)。"""
    starts, labels, cars = [], [], []
    for car in range(N_CARS):
        s, y = local_windows(blocks, injected, attacks, setting, car, fraction)
        starts.append(s)
        labels.append(y)
        cars.append(np.full(len(s), car))
    return np.concatenate(starts), np.concatenate(labels), np.concatenate(cars)


def eval_windows(blocks, injected, attacks, part: str) -> tuple:
    """公開或測試資料：老師窗口的最後 64 格，類別跟老師窗口一樣。回傳 (起點, 類別)。"""
    starts, labels = make_windows(select(blocks, part), injected, attacks, TEACHER_BINS)
    return starts + TEACHER_BINS - STUDENT_BINS, labels


def gather(counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """counts[起點 : 起點 + 64]，回傳 float32 的 [窗口, 64 格, 通道]。"""
    return counts[starts[:, None] + np.arange(STUDENT_BINS)].astype(np.float32)
