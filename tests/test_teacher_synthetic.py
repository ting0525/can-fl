import numpy as np

from canfl.teacher import synthetic
from canfl.teacher.text import Frames


def frames(ids, data, hz=1000.0):
    n = len(ids)
    return Frames(
        ts=np.arange(n) / hz,
        can_id=np.array(ids, np.uint16),
        dlc=np.full(n, 8, np.uint8),
        data=np.array(data, np.uint8).reshape(n, 8),
        injected=np.zeros(n, bool),
    )


def test_stats_and_choice_only_touch_unseen_ff_in_rate_band():
    # 0x100 每條都有（高頻），0x200 每 100 條一次（低頻，第 0 個位元組出現過 0xFF）
    ids = [0x200 if k % 100 == 0 else 0x100 for k in range(1000)]
    data = np.zeros((1000, 8), np.uint8)
    data[0, 0] = 0xFF
    st = synthetic.public_stats([frames(ids, data)])
    assert st.rate[0x200] < 20 < 50 < st.rate[0x100]
    assert st.ff_seen[0x200][0] and not st.ff_seen[0x200][1:].any()

    win = frames([0x100, 0x200, 0x100, 0xFFF], np.zeros((4, 8)))
    rng = np.random.default_rng(0)
    for _ in range(50):
        pos, byte = synthetic.choose(win, st, "low", rng)
        assert pos == 1 and byte != 0  # 只改低頻的 0x200，而且不改出現過 0xFF 的位元組
        pos, _ = synthetic.choose(win, st, "high", rng)
        assert pos in (0, 2)  # 0xFFF 填充報文不在統計裡、也不會被改

    out = synthetic.tamper(win, 1, 3)
    assert out.data[1, 3] == 0xFF and win.data[1, 3] == 0  # 原本的不動
    assert synthetic.choose(frames([0x300], np.zeros((1, 8))), st, "low", rng) is None
    p1 = synthetic.plan([win, win], st, "low", seed=5)
    assert p1 == synthetic.plan([win, win], st, "low", seed=5) and len(p1) == 2


def test_insert_keeps_length_and_recomputes_gaps():
    ts = np.arange(6) * 0.010  # 每 10 毫秒一條
    ids = np.array([0x100, 0x4E7, 0x100, 0x200, 0x4E7, 0x100], np.uint16)
    data = np.arange(48, dtype=np.uint8).reshape(6, 8)
    f = Frames(ts, ids, np.full(6, 8, np.uint8), data, np.zeros(6, bool))
    gaps = np.array([5.0, 90.0, 20.0, 7.0, 30.0, 30.0])
    out, g = synthetic.insert(f, gaps, src=1, at=3)
    assert len(out) == 6 and out.injected.tolist() == [False] * 3 + [True] + [False] * 2
    assert out.can_id.tolist() == [0x100, 0x4E7, 0x100, 0x4E7, 0x200, 0x4E7]
    assert np.array_equal(out.data[3], data[1])  # 重播 0x4E7 最近的一條
    assert out.ts[3] == (ts[2] + ts[3]) / 2  # 25 毫秒
    assert np.isclose(g[3], 15.0) and np.isclose(g[5], 15.0)  # 插入的、同 ID 下一條都重算
    assert g[[0, 1, 2, 4]].tolist() == [5.0, 90.0, 20.0, 7.0]  # 其他照原本
    assert f.can_id.tolist()[3] == 0x200  # 原本的沒被改


def test_choose_insert_only_low_rate_and_not_last():
    f = frames([0x10, 0x20, 0x10, 0x20], np.zeros((4, 8)))
    stats = synthetic.Stats({0x10: 5.0, 0x20: 100.0}, {})
    rng = np.random.default_rng(0)
    for _ in range(50):
        src, at = synthetic.choose_insert(f, stats, rng)
        assert f.can_id[src] == 0x10 and src < 3 and src < at <= 3
    assert synthetic.choose_insert(frames([0x20, 0x20], np.zeros((2, 8))), stats, rng) is None
