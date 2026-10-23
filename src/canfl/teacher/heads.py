"""S7b T1、T2：MOMENT 不動，在存好的特徵上換成非線性或「每個通道共用」的分類頭。

- MLPHead（T1）：標準化後接一層隱藏層，看線性是不是瓶頸。
- ChannelHead（T2）：29 個通道各自用同一組權重判斷，再對通道取最大值或平均。
  不管是哪個 ID 出事都用同一個判斷（S7 通道平均能推廣的原因），取最大值又不會被其他通道稀釋。

超參數跟 S7 一樣只在公開資料上用分組交叉驗證挑（fit_cv）。
"""

import itertools

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from canfl.teacher.probe import N_FOLDS

EPOCHS = 60
BATCH = 256
LR = 1e-3


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class TorchHead:
    """共用的訓練流程：標準化、AdamW 小批次訓練、固定亂數種子。子類別只定義 build。"""

    def __init__(self, n_classes: int, weight_decay: float, seed: int = 0, **kw):
        self.n_classes = n_classes
        self.weight_decay = weight_decay
        self.seed = seed
        self.kw = kw

    def build(self, dim: int) -> torch.nn.Module:
        raise NotImplementedError

    def standardize_stats(self, x: np.ndarray) -> tuple:
        mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale == 0] = 1.0
        return mean, scale

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TorchHead":
        dev = _device()
        torch.manual_seed(self.seed)
        self.mean, self.scale = self.standardize_stats(x)
        xs = torch.tensor((x - self.mean) / self.scale, dtype=torch.float32, device=dev)
        ys = torch.tensor(y, device=dev)
        self.net = self.build(x.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=self.weight_decay)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.net.train()
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(ys), generator=g).split(BATCH):
                idx = idx.to(dev)
                loss = torch.nn.functional.cross_entropy(self.net(xs[idx]), ys[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        """softmax 之前的分數。S11 的知識包存這個，學生端可以自己調溫度。"""
        dev = _device()
        out = []
        for i in range(0, len(x), 1024):
            xs = torch.tensor((x[i : i + 1024] - self.mean) / self.scale, device=dev)
            out.append(self.net(xs.float()).cpu())
        return torch.cat(out).numpy()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.softmax(torch.from_numpy(self.predict_logits(x)), dim=1).numpy()


class MLPHead(TorchHead):
    """T1：一層隱藏層（GELU、dropout 0.2）。"""

    def build(self, dim: int) -> torch.nn.Module:
        hidden = self.kw.get("hidden", 256)
        return torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden, self.n_classes),
        )


class _ChannelNet(torch.nn.Module):
    def __init__(self, n_channels: int, d: int, n_classes: int, hidden: int, pool: str):
        super().__init__()
        self.n_channels = n_channels
        self.pool = pool
        if hidden:
            self.score = torch.nn.Sequential(
                torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, n_classes)
            )
        else:
            self.score = torch.nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.score(x.view(len(x), self.n_channels, -1))  # [窗口, 通道, 類別]
        if self.pool == "max":
            return s.max(dim=1).values
        if self.pool == "lse":  # 平滑的最大值
            return torch.logsumexp(s, dim=1)
        return s.mean(dim=1)


class ChannelHead(TorchHead):
    """T2：輸入是 [窗口, 通道 × d] 的每個通道特徵（S7 的 F4）。所有通道共用同一組權重，
    標準化的平均和標準差也跨通道一起算，所以把通道的順序打亂，結果不變。"""

    def __init__(self, n_classes, weight_decay, n_channels, pool="max", hidden=0, **kw):
        super().__init__(n_classes, weight_decay, **kw)
        self.n_channels = n_channels
        self.pool = pool
        self.hidden = hidden

    def standardize_stats(self, x: np.ndarray) -> tuple:
        per = x.reshape(len(x) * self.n_channels, -1)
        mean = per.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = per.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale == 0] = 1.0
        return np.tile(mean, self.n_channels), np.tile(scale, self.n_channels)

    def build(self, dim: int) -> torch.nn.Module:
        d = dim // self.n_channels
        return _ChannelNet(self.n_channels, d, self.n_classes, self.hidden, self.pool)


def fit_cv(make, grid: dict, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple:
    """grid 的每種組合用分組交叉驗證打分數，挑最好的再用全部資料訓練。

    make(**組合) 回傳還沒訓練的分類頭。二分類看攻擊類的 F1，多類看 macro F1（跟 S7 一樣）。
    回傳 (分類頭, 挑中的組合, {組合文字: 分數})。
    """
    average = "binary" if len(np.unique(y)) == 2 else "macro"
    keys = list(grid)
    scores = {}
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        f1s = []
        for tr, va in GroupKFold(N_FOLDS).split(x, y, groups):
            pred = make(**params).fit(x[tr], y[tr]).predict_proba(x[va]).argmax(axis=1)
            f1s.append(f1_score(y[va], pred, average=average, zero_division=0))
        scores[_key(params)] = (round(float(np.mean(f1s)), 4), params)
    best_key = max(scores, key=lambda k: scores[k][0])
    best = scores[best_key][1]
    return make(**best).fit(x, y), best, {k: v[0] for k, v in scores.items()}


def _key(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in params.items())
