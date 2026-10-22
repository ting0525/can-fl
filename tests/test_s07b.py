"""S7b：分類頭、異常偵測、LoRA 的單元測試（CPU 上跑，不需要 MOMENT 權重）。"""

import numpy as np
import torch
from transformers import T5Config, T5EncoderModel

from canfl.teacher.adapt import LoRALinear, add_lora, random_patch_mask
from canfl.teacher.anomaly import (
    KNN,
    Gaussian,
    anomaly_metrics,
    calibrated_max,
    channel_scores,
    out_of_fold,
    tail_mask,
)
from canfl.teacher.heads import ChannelHead, MLPHead, fit_cv
from canfl.teacher.probe import score_held, score_task


def _two_blobs(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.integers(0, 2, size=n)
    x[y == 1] += 2.0
    return x, y


def test_mlp_head_learns_separable_data():
    x, y = _two_blobs()
    head = MLPHead(2, weight_decay=1e-4).fit(x, y)
    assert (head.predict_proba(x).argmax(axis=1) == y).mean() > 0.95


def test_channel_head_ignores_channel_order():
    # 所有通道共用權重、標準化也跨通道算，所以打亂通道順序，輸出不變
    rng = np.random.default_rng(0)
    n, c, d = 120, 5, 3
    x = rng.normal(size=(n, c, d)).astype(np.float32)
    y = rng.integers(0, 2, size=n)
    x[y == 1, rng.integers(0, c), :] += 3.0  # 攻擊窗口：某一個通道異常
    head = ChannelHead(2, weight_decay=1e-3, n_channels=c, pool="max").fit(x.reshape(n, -1), y)
    perm = x[:, rng.permutation(c), :]
    a = head.predict_proba(x.reshape(n, -1))
    b = head.predict_proba(perm.reshape(n, -1))
    assert np.allclose(a, b, atol=1e-5)


def test_fit_cv_picks_from_grid_and_scores_every_combination():
    x, y = _two_blobs()
    groups = np.arange(len(y)) // 20
    head, best, scores = fit_cv(
        lambda **p: MLPHead(2, **p), {"weight_decay": (1e-4, 1e-1)}, x, y, groups
    )
    assert set(scores) == {"weight_decay=0.0001", "weight_decay=0.1"}
    assert best["weight_decay"] in (1e-4, 1e-1)


def test_score_task_and_held_accept_custom_fit():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 40)
    x = rng.normal(size=(len(y), 4)).astype(np.float32) + y[:, None]
    groups = np.arange(len(y)) // 10

    def fit(x, t, g, n):
        return MLPHead(n, weight_decay=1e-4).fit(x, t), {"weight_decay": 1e-4}, {}

    r = score_task("B", x, x, y, groups, y, fit)
    assert r["chosen"] == {"weight_decay": 1e-4}
    assert set(r) >= {"five", "binary"}
    h = score_held("gear", x, x, y, groups, y, fit)
    assert 0 <= h["held_out_detection"] <= 1


def test_anomaly_scores_rank_outliers_above_normal():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(300, 4)).astype(np.float32)
    odd = normal[:50] + 6.0
    for make in (Gaussian, KNN):
        model = make().fit(normal)
        assert model.score(odd).min() > np.median(model.score(normal))


def test_out_of_fold_scores_come_from_models_without_that_group():
    # 每組是同一個點重複多次：同組的點如果在訓練資料裡，kNN 距離會是 0
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(10, 3)).astype(np.float32)
    x = np.repeat(centers, 5, axis=0)
    groups = np.repeat(np.arange(10), 5)
    assert (out_of_fold(KNN, x, groups) > 1e-4).all()


def test_channel_scores_and_calibrated_max_find_the_odd_channel():
    rng = np.random.default_rng(0)
    n, c, d = 200, 4, 3
    normal = rng.normal(size=(n, c, d)).astype(np.float32)
    normal[:, 0] *= 10  # 第 0 個通道平常就很亂
    test = rng.normal(size=(20, c, d)).astype(np.float32)
    test[:, 0] *= 10
    test[:10, 2] += 5.0  # 前 10 個窗口：第 2 個通道異常
    groups = np.arange(n) // 20
    norm_ch, test_ch = channel_scores(
        Gaussian, normal.reshape(n, -1), groups, c, test.reshape(20, -1)
    )
    assert norm_ch.shape == (n, c) and test_ch.shape == (20, c)
    _, score = calibrated_max(norm_ch, test_ch)
    assert score[:10].min() > score[10:].max()


def test_anomaly_metrics_threshold_and_per_attack():
    y5 = np.array([0, 0, 0, 0, 1, 2, 3, 4])
    score = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.95, 0.1, 0.7])
    r = anomaly_metrics(y5, score, threshold=0.5)
    assert r["false_positive_rate"] == 0.25
    assert r["detection_by_attack"] == {"dos": 1.0, "fuzzy": 1.0, "gear": 0.0, "rpm": 1.0}


def test_tail_mask_hides_last_64_bins():
    m = tail_mask(2, 512, "cpu")
    assert m[:, :448].all() and not m[:, 448:].any()


def test_random_patch_mask_hides_30_percent_of_whole_patches():
    m = random_patch_mask(4, torch.Generator().manual_seed(0), "cpu")
    assert m.shape == (4, 512)
    patches = m.view(4, 64, 8)
    assert ((patches.sum(dim=2) == 0) | (patches.sum(dim=2) == 8)).all()  # 整個 patch 一起遮
    assert ((patches[:, :, 0] == 0).sum(dim=1) == 19).all()  # 64 × 0.3 ≈ 19


def test_lora_starts_identical_and_only_lora_is_trainable():
    base = torch.nn.Linear(6, 4)
    lora = LoRALinear(base)
    x = torch.randn(3, 6)
    assert torch.allclose(lora(x), base(x))
    trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert trainable == ["a", "b"]


def test_add_lora_wraps_q_and_v_of_every_t5_attention():
    cfg = T5Config(d_model=16, num_layers=2, num_heads=2, d_kv=8, d_ff=32)
    model = T5EncoderModel(cfg).encoder.eval()  # 關掉 dropout，前後才能比
    x = torch.randn(1, 5, 16)
    before = model(inputs_embeds=x).last_hidden_state
    params = add_lora(model)
    assert len(params) == 2 * 2 * 2  # 2 層 × q、v × a、b
    after = model(inputs_embeds=x).last_hidden_state
    assert torch.allclose(before, after, atol=1e-6)
