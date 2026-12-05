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
