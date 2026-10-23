"""S12b 擾動窗口的單元測試。"""

import numpy as np

from canfl.data.split import TEACHER_BINS
from canfl.distill.augment import START_RANGE, allowed_channels, inject, judge, make_augmented
from canfl.distill.s12b import public_and_augmented

NAMES = ["002", "316", "43f", "545", "unknown", "total"]


def test_allowed_channels_skip_gear_rpm_unknown_and_total():
    assert allowed_channels(NAMES).tolist() == [0, 3]


def test_inject_adds_to_one_channel_and_total_from_start():
    w = np.ones((10, 6), np.uint16)
    out = inject(w, channel=3, start=6, extra=np.array([2, 3, 0, 5]), total=5)
    assert out[:6].tolist() == w[:6].tolist()  # 起點之前不變
    assert out[6:, 3].tolist() == [3, 4, 1, 6] and out[6:, 5].tolist() == [3, 4, 1, 6]
    assert (out[:, [0, 1, 2, 4]] == 1).all() and (w == 1).all()  # 其他通道和原本的窗口不變


def test_make_augmented_settings_stay_in_range_and_are_reproducible():
    counts = np.ones((2000, 6), np.uint16)
    starts = np.array([0, 700])
    a = make_augmented(counts, starts, allowed_channels(NAMES), 5, np.random.default_rng(0))
    b = make_augmented(counts, starts, allowed_channels(NAMES), 5, np.random.default_rng(0))
    assert a["windows"].shape == (4, TEACHER_BINS, 6) and a["windows"].dtype == np.uint16
    assert set(a["channel"].tolist()) <= {0, 3}
    assert ((a["start"] >= START_RANGE[0]) & (a["start"] <= START_RANGE[1])).all()
    assert a["base_starts"].tolist() == [0, 0, 700, 700]
    assert (a["windows"] == b["windows"]).all()
    # 擾動過的通道在最後一段變多，總數也一樣多
    w, c, st = a["windows"][0], a["channel"][0], a["start"][0]
    assert (w[st:, c].astype(int) - 1 == w[st:, 5].astype(int) - 1).all()


def test_judge_counts_attack_share_by_rate():
    aug = {"rate": np.array([3.5, 5.0, 7.0, 7.5]), "start": np.array([480, 300, 300, 450])}
    r = judge(np.array([0.2, 0.9, 0.8, 0.6]), aug)
    assert r["attack_share"] == 0.75
    assert r["by_rate"] == {"3-4.5": 0.0, "4.5-6": 1.0, "6-8.01": 1.0}
    assert r["by_bins_in_last_64"]["24-48"] == 0.0  # 480 開始，最後 64 格裡只擾動 32 格


def test_augmented_windows_come_only_from_the_training_part():
    groups = np.repeat(np.arange(10), 4)
    pack = {
        "groups": groups,
        "starts": np.arange(40) * 64,
        "x": np.zeros((40, 64, 3), np.uint16),
        "label": np.zeros(40, np.int8),
        "logits": np.zeros((40, 2), np.float32),
    }
    aug = {
        "base_starts": np.repeat(pack["starts"], 2),
        "x": np.ones((80, 64, 3), np.uint16),
        "logits_main": np.zeros((80, 2), np.float32),
    }
    pub, val = public_and_augmented(pack, aug, None)
    assert len(pub["x"]) + len(val[0]) == 40
    assert len(pub["x_aug"]) == 2 * len(pub["x"])  # 只有 80% 那份的來源窗口


def test_channel_scores_point_at_the_odd_channel():
    from canfl.teacher.attribution import channel_scores
    from canfl.teacher.heads import ChannelHead

    rng = np.random.default_rng(0)
    n, c, d = 2000, 4, 2
    x = rng.normal(size=(n, c, d)).astype(np.float32)
    y = rng.integers(0, 2, size=n)
    odd = rng.integers(0, c, size=n)
    x[y == 1, odd[y == 1], :] += 6.0  # 攻擊：隨機一個通道異常
    head = ChannelHead(2, 1e-3, n_channels=c, pool="lse", hidden=64).fit(x.reshape(n, -1), y)
    s = channel_scores(head, x.reshape(n, -1))
    assert s.shape == (n, c)
    assert (s[y == 1].argmax(axis=1) == odd[y == 1]).mean() > 0.9
