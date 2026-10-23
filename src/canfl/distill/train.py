"""S12 學生的蒸餾訓練：本地窗口用真實標籤，公開窗口跟一個目標分布比。

目標分布是老師的軟標籤（蒸餾），或是真實標籤的 one-hot（「多了公開資料」的對照組）。
兩組只差在這裡，其他設定都一樣。只吃 numpy 陣列，跟資料怎麼傳無關。
"""

import numpy as np
import torch
from sklearn.metrics import f1_score

from canfl.student.model import StudentLSTM
from canfl.student.train import BATCH, EPOCHS, LR, predict_proba


def soft_targets(logits: np.ndarray, T: float) -> np.ndarray:
    """老師的 logits 除以溫度 T 再 softmax。T 越大，分布越平。"""
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.eye(n_classes, dtype=np.float32)[y]


def mixed_loss(logits, target, is_pub, T: float, lam: float):
    """一批的平均損失。

    本地窗口（is_pub 為 False）：交叉熵，target 是真實標籤的 one-hot。
    公開窗口：λ·T²·KL(target ‖ softmax(logits / T))，target 是溫度 T 下的目標分布。
    T² 是 Hinton 等人（2015）的做法，讓梯度大小不隨 T 改變。
    """
    loss = torch.zeros((), device=logits.device)
    local = ~is_pub
    if local.any():
        loss = loss - (target[local] * torch.log_softmax(logits[local], dim=1)).sum()
    if is_pub.any():
        q = target[is_pub]
        logp = torch.log_softmax(logits[is_pub] / T, dim=1)
        loss = loss + lam * T * T * (q * (torch.log(q.clamp_min(1e-12)) - logp)).sum()
    return loss / len(logits)


def fit_mixed(
    x_local: np.ndarray,
    y_local: np.ndarray,
    x_pub: np.ndarray,
    q_pub: np.ndarray,
    n_classes: int,
    stats: tuple,
    val: tuple,
    device: str = "cpu",
    seed: int = 0,
    epochs: int = EPOCHS,
    T: float = 1.0,
    lam: float = 1.0,
) -> tuple:
    """從頭訓練一個學生：本地和公開窗口混在一起打亂分批。x_pub 是空的就只用本地資料。

    val=(x, y)：每輪打分數（二分類看攻擊類的 F1，多類看 macro F1），留下最好的那輪；分數一樣
    時挑驗證損失最低的。驗證集很容易，F1 常常很早就到 1，只看 F1 會停在太早的那輪。
    回傳 (模型, 挑中的輪數, 每輪紀錄)。
    """
    torch.manual_seed(seed)
    model = StudentLSTM(x_local.shape[2], n_classes, mean=stats[0], std=stats[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xs = torch.from_numpy(np.concatenate([x_local, x_pub]).astype(np.float32))
    target = torch.from_numpy(np.concatenate([one_hot(y_local, n_classes), q_pub]))
    is_pub = torch.zeros(len(xs), dtype=torch.bool)
    is_pub[len(x_local) :] = True
    g = torch.Generator().manual_seed(seed)
    average = "binary" if n_classes == 2 else "macro"
    history, best, best_state = [], None, None
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(xs), generator=g).split(BATCH):
            logits = model(xs[idx].to(device))
            loss = mixed_loss(logits, target[idx].to(device), is_pub[idx].to(device), T, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        h = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4)}
        h.update(evaluate(model, val, device, average))
        history.append(h)
        if best is None or rank(h) > rank(best):
            best = h
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best["epoch"], history


def evaluate(model, val: tuple, device: str, average: str) -> dict:
    """驗證集的 F1 和平均交叉熵。"""
    proba = predict_proba(model, val[0], device)
    pred = proba.argmax(axis=1)
    loss = -np.log(np.clip(proba[np.arange(len(pred)), val[1]], 1e-12, None)).mean()
    f1 = f1_score(val[1], pred, average=average, zero_division=0)
    return {"val": round(float(f1), 4), "val_loss": round(float(loss), 5)}


def rank(h: dict) -> tuple:
    """挑輪數和超參數的順序：先比驗證 F1，一樣時比驗證損失（越低越好）。"""
    return (h["val"], -h["val_loss"])
