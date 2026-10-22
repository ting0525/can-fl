"""學生的訓練、預測、推論計時。只吃 numpy 陣列，跟資料從哪來、怎麼傳無關。"""

import statistics
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from canfl.student.data import STUDENT_BINS
from canfl.student.model import StudentLSTM

EPOCHS = 30
BATCH = 128
LR = 1e-3


class StudentHead:
    """包成跟老師分類頭一樣的介面（predict_proba），可以直接用 probe.score_task 評估。"""

    def __init__(self, model: StudentLSTM, device: str):
        self.model = model
        self.device = device

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return predict_proba(self.model, x, self.device)


@torch.no_grad()
def predict_proba(model: torch.nn.Module, x: np.ndarray, device: str, batch: int = 2048):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i : i + batch]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def fit_student(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    stats: tuple,
    val: tuple | None = None,
    device: str = "cpu",
    seed: int = 0,
    epochs: int = EPOCHS,
) -> tuple:
    """從頭訓練一個學生。val=(x, y) 時每輪在驗證集上打分數（二分類看攻擊類的 F1，多類看
    macro F1），留下最好的那輪；沒有驗證集就用最後一輪。回傳 (模型, 挑中的輪數, 每輪紀錄)。"""
    torch.manual_seed(seed)
    model = StudentLSTM(x.shape[2], n_classes, mean=stats[0], std=stats[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xs = torch.from_numpy(x)
    ys = torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    average = "binary" if n_classes == 2 else "macro"
    history, best, best_state = [], -1.0, None
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(ys), generator=g).split(BATCH):
            loss = torch.nn.functional.cross_entropy(
                model(xs[idx].to(device)), ys[idx].to(device)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        h = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4)}
        if val is not None:
            pred = predict_proba(model, val[0], device).argmax(axis=1)
            h["val"] = round(float(f1_score(val[1], pred, average=average, zero_division=0)), 4)
            if h["val"] > best:
                best = h["val"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(h)
    chosen = epochs
    if best_state is not None:
        model.load_state_dict(best_state)
        chosen = max(history, key=lambda h: h["val"])["epoch"]
    return model, chosen, history


def cpu_latency(model: torch.nn.Module, n_channels: int, runs: int = 300) -> dict:
    """成功標準 3：CPU 單執行緒、一次一個窗口的推論時間（毫秒）。"""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m = model.to("cpu").eval()
        x = torch.zeros(1, STUDENT_BINS, n_channels)
        times = []
        with torch.no_grad():
            for i in range(runs + 30):
                t0 = time.perf_counter()
                m(x)
                if i >= 30:  # 前 30 次暖機不算
                    times.append((time.perf_counter() - t0) * 1000)
    finally:
        torch.set_num_threads(threads)
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[int(0.95 * len(times)) - 1], 3),
        "runs": runs,
        "threads": 1,
    }
