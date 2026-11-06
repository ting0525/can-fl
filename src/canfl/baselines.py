"""2.1-4 簡單基準（先做老師 2.2-7 要比的三個）。都只用公開組的正常窗口擬合，分數越大越可疑。

- 訊息數高斯：每個窗口各 ID 出現幾次，每個 ID 一個常態分布，分數＝平均 z 平方。POC 用的是每 10 ms
  的訊息數（S12b 發現它在 Car-Hacking 就抓得到全部攻擊），這裡改從報文算。
- 間隔 z 分數：每個 ID 的同 ID 間隔的平均和標準差，分數＝窗口裡報文 |z| 的平均（上限 10；沒看過的
  ID 算 10）。精神同 Song 2016 的間隔偵測和每個 ID 的統計殘差（PIRD 2026）。
- OCSVM：標準化後的訊息數特徵上做 one-class SVM（Schölkopf 2001），nu＝0.01。
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

Z_CAP = 10.0


def id_vocab(can_id_windows: list[np.ndarray]) -> dict[int, int]:
    ids = np.unique(np.concatenate(can_id_windows))
    return {int(i): k for k, i in enumerate(ids)}


def counts(can_id_windows: list[np.ndarray], vocab: dict[int, int]) -> np.ndarray:
    """每個窗口各 ID 出現幾次；沒看過的 ID 算在最後一欄。"""
    x = np.zeros((len(can_id_windows), len(vocab) + 1))
    other = len(vocab)
    for r, ids in enumerate(can_id_windows):
        cols = np.array([vocab.get(int(i), other) for i in ids])
        np.add.at(x[r], cols, 1)
    return x


class CountGaussian:
    def fit(self, x: np.ndarray):
        self.mu = x.mean(0)
        self.sd = x.std(0) + 0.5  # 很少變動的欄位不要讓 z 爆掉
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return (((x - self.mu) / self.sd) ** 2).mean(1)


class GapZ:
    def fit(self, can_id_windows: list[np.ndarray], gap_windows: list[np.ndarray]):
        ids = np.concatenate(can_id_windows)
        gaps = np.concatenate(gap_windows)
        ok = ~np.isnan(gaps)
        self.stats = {}
        for i in np.unique(ids):
            g = gaps[ok & (ids == i)]
            if len(g) > 1:
                self.stats[int(i)] = (float(g.mean()), float(g.std()) + 0.1)
        return self

    def score(self, can_id_windows, gap_windows) -> np.ndarray:
        out = np.empty(len(can_id_windows))
        for r, (ids, gaps) in enumerate(zip(can_id_windows, gap_windows, strict=True)):
            z = np.full(len(ids), Z_CAP)
            for k, (i, g) in enumerate(zip(ids.tolist(), gaps.tolist(), strict=True)):
                st = self.stats.get(i)
                if st is not None and not np.isnan(g):
                    z[k] = min(abs(g - st[0]) / st[1], Z_CAP)
            out[r] = z.mean()
        return out


class CountOCSVM:
    def fit(self, x: np.ndarray, max_n: int = 4000, seed: int = 0):
        rng = np.random.default_rng(seed)
        if len(x) > max_n:
            x = x[rng.choice(len(x), max_n, replace=False)]
        self.sc = StandardScaler().fit(x)
        self.svm = OneClassSVM(nu=0.01, gamma="scale").fit(self.sc.transform(x))
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return -self.svm.decision_function(self.sc.transform(x))
