"""S7b T3、T4：只用正常資料的異常偵測，不需要攻擊標籤，所以每種攻擊都算「沒看過」。

- T3：特徵離正常資料多遠。Gaussian（馬氏距離，Ledoit-Wolf 收縮共變異數）或 kNN（餘弦距離）。
  每個通道分開的版本，每個通道各自建正常模型，再取「最不正常的通道」。
- T4：MOMENT 零樣本重建誤差，見 reconstruction_errors。

門檻定在公開資料正常窗口分數的 99 百分位（目標誤報率約 1%）。相鄰窗口重疊 7/8，
拿正常窗口自己算分數會偏低，所以公開資料的分數用分組交叉擬合（out_of_fold）：
每個窗口都用「沒包含它那段時間」的資料建的模型來打分數。
"""

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from canfl.data.split import TARGET_BINS
from canfl.teacher.probe import ATTACKS, N_FOLDS

QUANTILE = 0.99
KNN_K = 5
# 重建誤差除以標準差時的下限（訊息數／10 ms）。前 448 格完全不變的通道標準差幾乎是 0，
# 最後 64 格只要多一則訊息，誤差就會大到蓋過其他通道
STD_FLOOR = 0.1


class Gaussian:
    """標準化後用 Ledoit-Wolf 估共變異數，分數是馬氏距離的平方。"""

    def fit(self, x: np.ndarray) -> "Gaussian":
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        lw = LedoitWolf().fit((x - self.mean) / self.scale)
        self.precision = lw.precision_.astype(np.float32)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.mean) / self.scale).astype(np.float32)
        return np.einsum("ij,jk,ik->i", z, self.precision, z)


class KNN:
    """分數是到最近 k 個正常窗口的平均歐氏距離（特徵先用正常資料標準化）。

    不用餘弦距離：餘弦只看方向，整體放大的異常（例如每一維都變大）會被當成正常。
    """

    def __init__(self, k: int = KNN_K):
        self.k = k

    def fit(self, x: np.ndarray) -> "KNN":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.ref = torch.tensor((x - self.mean) / self.scale, device=dev).float()
        return self

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(x), 1024):
            q = (x[i : i + 1024] - self.mean) / self.scale
            d = torch.cdist(torch.tensor(q, device=self.ref.device).float(), self.ref)
            k = min(self.k, d.shape[1])
            out.append(d.topk(k, dim=1, largest=False).values.mean(dim=1).cpu())
        return torch.cat(out).numpy()


def out_of_fold(make, x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """x 全是正常窗口。每個窗口的分數來自沒用到它那一段時間的模型。"""
    scores = np.zeros(len(x), dtype=np.float32)
    for tr, va in GroupKFold(N_FOLDS).split(x, groups=groups):
        scores[va] = make().fit(x[tr]).score(x[va])
    return scores


def window_scores(make, normal: np.ndarray, groups: np.ndarray, *others: np.ndarray) -> list:
    """整個窗口一個分數。回傳 [正常窗口的交叉擬合分數, 其他各份資料的分數…]。"""
    model = make().fit(normal)
    return [out_of_fold(make, normal, groups), *(model.score(x) for x in others)]


def channel_scores(make, normal, groups, n_channels: int, *others) -> list:
    """每個通道各自建正常模型。normal 和 others 是 [窗口, 通道 × d]，回傳 [窗口, 通道] 的分數。"""
    per = [x.reshape(len(x), n_channels, -1) for x in (normal, *others)]
    cols = [np.zeros((len(x), n_channels), dtype=np.float32) for x in per]
    for c in range(n_channels):
        res = window_scores(make, per[0][:, c], groups, *(x[:, c] for x in per[1:]))
        for col, s in zip(cols, res, strict=True):
            col[:, c] = s
    return cols


def calibrated_max(normal_ch: np.ndarray, *others_ch: np.ndarray) -> list:
    """把每個通道的分數用它在正常資料上的平均和標準差換成 z 分數，再取最大的通道。
    各 ID 平常的變化幅度差很多，不換算的話最大值總是落在平常就很亂的那幾個通道。"""
    mu = normal_ch.mean(axis=0)
    sd = normal_ch.std(axis=0)
    sd[sd == 0] = 1.0
    return [((x - mu) / sd).max(axis=1) for x in (normal_ch, *others_ch)]


def anomaly_metrics(y5: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """y5 是五類的真實標籤。超過門檻就判成攻擊。"""
    truth = y5 != 0
    pred = score > threshold
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    normal = y5 == 0
    return {
        "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(fp / max(int(normal.sum()), 1), 4),
        "false_positives": fp,
        "false_negatives": fn,
        "auroc": round(float(roc_auc_score(truth, score)), 5),
        "detection_by_attack": {
            a: round(float(pred[y5 == k + 1].mean()), 4) for k, a in enumerate(ATTACKS)
        },
        # 只看正常和那一種攻擊時的 AUROC，跟 S7 X1 的括號那欄對應
        "auroc_by_attack": {
            a: round(float(roc_auc_score(y5[pair] != 0, score[pair])), 5)
            for a, pair in ((a, normal | (y5 == k + 1)) for k, a in enumerate(ATTACKS))
        },
        "threshold": float(threshold),
    }


def evaluate_scores(public_normal: np.ndarray, test: np.ndarray, y_test: np.ndarray) -> dict:
    """門檻＝公開資料正常窗口（交叉擬合）分數的 99 百分位，在測試集上算指標。"""
    return anomaly_metrics(y_test, test, float(np.quantile(public_normal, QUANTILE)))


def tail_mask(n_windows: int, seq_len: int, device) -> torch.Tensor:
    """遮住最後 64 格（D17 的標註範圍），1 是看得到、0 是遮住，跟 MOMENT 的慣例一樣。"""
    mask = torch.ones(n_windows, seq_len, device=device)
    mask[:, -TARGET_BINS:] = 0
    return mask


@torch.no_grad()
def reconstruction_errors(model: torch.nn.Module, x: torch.Tensor, masked: bool) -> torch.Tensor:
    """T4：x 是 [窗口, 512 格, 通道]。回傳每個通道在最後 64 格的重建誤差 [窗口, 通道]。

    masked=False：MOMENT 官方的零樣本異常偵測，整段直接重建（detect_anomalies 的做法）。
    masked=True：遮住最後 64 格，只看前面 448 格去補，補不回來就是異常。
    誤差在 MOMENT 正規化後的尺度上算（除以每個通道的標準差），各通道才能比較。
    """
    x_enc = x.transpose(1, 2).float()
    n, _, t = x_enc.shape
    observed = torch.ones(n, t, device=x.device)
    mask = tail_mask(n, t, x.device) if masked else observed
    if masked:
        out = model.reconstruction(x_enc=x_enc, input_mask=observed, mask=mask)
    else:
        out = model.reconstruct(x_enc=x_enc, input_mask=observed)
    stdev = model.normalizer.stdev.clamp(min=STD_FLOOR)  # 這次前向算的統計量，[窗口, 通道, 1]
    err = ((x_enc - out.reconstruction.float()) / stdev) ** 2
    return err[:, :, -TARGET_BINS:].mean(dim=2)
