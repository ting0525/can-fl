"""學生模型：一層 LSTM 讀完 64 格，用最後的隱藏狀態分類。

輸入先取 log(1 + 訊息數)，再用公開資料的平均和標準差標準化。這兩組數字存成模型的 buffer：
跟權重一起存、一起傳，FedAvg 時每台車都一樣（都來自公開資料），平均後也不會變。
不像 MOMENT 每個窗口各自正規化，學生保留絕對的訊息數，DoS 和 Fuzzy 才分得開（S7）。
"""

import numpy as np
import torch

HIDDEN = 64


def input_stats(x: np.ndarray) -> tuple:
    """x 是 [窗口, 格, 通道] 的訊息數，回傳每個通道 log1p 後的 (平均, 標準差)。"""
    z = np.log1p(x.reshape(-1, x.shape[-1]).astype(np.float64))
    std = z.std(axis=0)
    std[std < 1e-3] = 1.0  # 幾乎不變的通道不放大
    return z.mean(axis=0).astype(np.float32), std.astype(np.float32)


class StudentLSTM(torch.nn.Module):
    def __init__(self, n_channels: int, n_classes: int, hidden: int = HIDDEN, mean=None, std=None):
        super().__init__()
        self.register_buffer(
            "mean", torch.zeros(n_channels) if mean is None else torch.as_tensor(mean)
        )
        self.register_buffer("std", torch.ones(n_channels) if std is None else torch.as_tensor(std))
        self.lstm = torch.nn.LSTM(n_channels, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x：[窗口, 64 格, 通道] 的訊息數，回傳 logits。"""
        z = (torch.log1p(x) - self.mean) / self.std
        _, (h, _) = self.lstm(z)
        return self.head(h[-1])


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
