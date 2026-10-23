"""S12 蒸餾訓練的單元測試（CPU，假資料）。"""

import numpy as np
import torch

from canfl.distill.s12 import combos
from canfl.distill.train import fit_mixed, mixed_loss, one_hot, rank, soft_targets
from canfl.student.data import STUDENT_BINS
from canfl.student.model import input_stats
from canfl.student.train import predict_proba


def test_soft_targets_sum_to_one_and_flatten_with_temperature():
    logits = np.array([[0.0, 4.0], [2.0, -2.0]], np.float32)
    q1, q4 = soft_targets(logits, 1.0), soft_targets(logits, 4.0)
    assert np.allclose(q1.sum(axis=1), 1) and np.allclose(q4.sum(axis=1), 1)
    assert np.allclose(q1[0, 1], 1 / (1 + np.exp(-4)), atol=1e-6)
    assert q4[0, 1] < q1[0, 1] and q4[0, 1] > 0.5  # 溫度高，分布變平但方向不變


def test_mixed_loss_is_cross_entropy_for_local_and_one_hot_targets():
    torch.manual_seed(0)
    logits = torch.randn(6, 2)
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    target = torch.from_numpy(one_hot(y.numpy(), 2))
    ce = torch.nn.functional.cross_entropy(logits, y)
    local = torch.zeros(6, dtype=torch.bool)
    # 全是本地窗口：就是交叉熵
    assert torch.allclose(mixed_loss(logits, target, local, 1.0, 1.0), ce)
    # 全是公開窗口、目標是 one-hot、T=1：KL 等於交叉熵，再乘上 λ
    assert torch.allclose(mixed_loss(logits, target, ~local, 1.0, 2.0), 2 * ce)


def test_mixed_loss_scales_with_temperature_squared():
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    q = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    pub = torch.ones(2, dtype=torch.bool)
    logp = torch.log_softmax(logits / 2.0, dim=1)
    kl = (q * (torch.log(q) - logp)).sum() / 2
    assert torch.allclose(mixed_loss(logits, q, pub, 2.0, 1.0), 4 * kl)


def test_student_learns_attacks_only_from_public_soft_labels():
    # 本地只有正常窗口；攻擊只出現在公開窗口，而且只有軟標籤：學生要靠蒸餾學會
    rng = np.random.default_rng(0)
    x = rng.poisson(2, size=(900, STUDENT_BINS, 3)).astype(np.float32)
    y = np.zeros(900, np.int64)
    y[300:] = rng.integers(0, 2, size=600)
    x[y == 1, -20:, 1] += 20
    x_local, y_local = x[:200], y[:200] * 0  # 本地：前 200 個都是正常
    x_local = x_local.copy()
    x_local[:, -20:, 1] = rng.poisson(2, size=(200, 20))  # 把裡面混到的攻擊也清掉
    teacher = np.where(y[300:700, None] == 1, [[-3.0, 3.0]], [[3.0, -3.0]]).astype(np.float32)
    q = soft_targets(teacher, 2.0)
    stats = input_stats(x[:300])
    val = (x[700:], y[700:])
    model, epoch, hist = fit_mixed(
        x_local, y_local, x[300:700], q, 2, stats, val, epochs=15, T=2.0, lam=1.0
    )
    assert 1 <= epoch <= 15 and len(hist) == 15
    acc = (predict_proba(model, x[700:], "cpu").argmax(axis=1) == y[700:]).mean()
    assert acc > 0.9


def test_rank_prefers_lower_validation_loss_when_f1_ties():
    a = {"val": 1.0, "val_loss": 0.05}
    b = {"val": 1.0, "val_loss": 0.01}
    c = {"val": 0.99, "val_loss": 0.001}
    assert max([a, b, c], key=rank) is b


def test_fit_mixed_without_public_windows_trains_on_local_only():
    rng = np.random.default_rng(1)
    x = rng.poisson(2, size=(500, STUDENT_BINS, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=500)
    x[y == 1, -20:, 1] += 20
    empty_x, empty_q = x[:0], np.zeros((0, 2), np.float32)
    model, epoch, hist = fit_mixed(
        x[:400], y[:400], empty_x, empty_q, 2, input_stats(x[:100]), (x[400:], y[400:]), epochs=10
    )
    assert hist[epoch - 1]["val"] == max(h["val"] for h in hist)
    assert (predict_proba(model, x[400:], "cpu").argmax(axis=1) == y[400:]).mean() > 0.9


def test_hyperparameter_grids():
    assert combos("local") == [None]
    assert len(combos("hard")) == 3 and all(t == 1.0 for t, _ in combos("hard"))
    assert len(combos("kd")) == 9 and combos("kd_seen") == combos("kd")
