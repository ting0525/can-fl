"""S11 知識包的單元測試（CPU，假資料）。"""

import numpy as np
from sklearn.metrics import roc_auc_score

from canfl.data.split import TARGET_BINS, TEACHER_BINS
from canfl.distill.pack import (
    attack_prob,
    build_pack,
    load_pack,
    oof_logits,
    save_pack,
    soft_stats,
    student_windows,
)


class Memorizer:
    """看過的列給「攻擊」，沒看過的給「正常」：拿來檢查交叉擬合有沒有偷看。"""

    def fit(self, x, t):
        self.seen = {float(v) for v in x[:, 0]}
        return self

    def predict_logits(self, x):
        seen = np.array([float(v) in self.seen for v in x[:, 0]])
        return np.stack([np.where(seen, 0.0, 1.0), np.where(seen, 1.0, 0.0)], axis=1)


def test_oof_logits_come_from_models_that_did_not_see_the_window():
    x = np.arange(50, dtype=np.float32)[:, None]
    groups = np.repeat(np.arange(10), 5)
    z = oof_logits(Memorizer, x, np.zeros(50, np.int64), groups)
    assert z.shape == (50, 2)
    assert (z.argmax(axis=1) == 0).all()  # 每一列都是「沒看過」


def test_student_windows_are_the_last_64_bins():
    counts = np.arange(2000 * 3).reshape(2000, 3)
    w = student_windows(counts, np.array([0, 100]))
    assert w.shape == (2, TARGET_BINS, 3) and w.dtype == np.uint16
    assert (w[1] == counts[100 + TEACHER_BINS - TARGET_BINS : 100 + TEACHER_BINS]).all()


def _toy(n=2000, c=3, d=2, seed=0):
    # 分類頭固定訓練 60 輪、每批 256 個：窗口太少的話總步數不夠，會停在隨機起點附近
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 5, size=(n * 10 + TEACHER_BINS, c))
    starts = np.arange(n) * 10
    y = np.tile(np.arange(5), n // 5)
    groups = np.repeat(np.arange(8), n // 8)
    x = rng.normal(size=(n, c, d)).astype(np.float32)
    x[y != 0, 1, :] += 6.0  # 攻擊：第 1 個通道異常
    return counts, starts, y, groups, x.reshape(n, -1)


# T2 在 S7b 挑到的設定。線性的通道頭（hidden 0）在固定的學習率和輪數下學得很慢，假資料上學不起來
GRID = {"pool": ("lse",), "hidden": (64,), "weight_decay": (1e-3,)}


def test_build_pack_drops_the_held_attack_and_learns_the_task():
    counts, starts, y, groups, x = _toy()
    pack, chosen, cv, _ = build_pack(counts, starts, y, groups, x, held="gear", grid=GRID)
    assert 3 not in pack["label"]  # gear 是第 3 類
    n = int((y != 3).sum())
    assert len(pack["x"]) == len(pack["logits"]) == len(pack["logits_seen"]) == n
    assert (pack["x"][0] == student_windows(counts, starts[:1])[0]).all()
    assert chosen == {"pool": "lse", "hidden": 64, "weight_decay": 1e-3} and len(cv) == 1
    # 交叉擬合的分數也要把攻擊排在正常前面（老師真的學到了，不是全部猜同一類）
    assert roc_auc_score(pack["label"] != 0, attack_prob(pack["logits"])) > 0.9


def test_pack_round_trip(tmp_path):
    pack = {"x": np.ones((2, 4, 3), np.uint16), "logits": np.zeros((2, 2), np.float32)}
    size = save_pack(tmp_path / "p.npz", pack, {"held_out": None, "teacher": "t2"})
    got, meta = load_pack(tmp_path / "p.npz")
    assert size > 0 and meta == {"held_out": None, "teacher": "t2"}
    assert (got["x"] == pack["x"]).all() and got["x"].dtype == np.uint16


def test_soft_stats_histogram_and_uncertain_share():
    logits = np.log(np.array([[0.995, 0.005], [0.5, 0.5], [0.02, 0.98]]))
    assert np.allclose(attack_prob(logits), [0.005, 0.5, 0.98])
    s = soft_stats(logits, np.array([0, 0, 3]))
    assert s["histogram"] == {
        "<0.01": 1,
        "0.01-0.1": 0,
        "0.1-0.5": 0,
        "0.5-0.9": 1,
        "0.9-0.99": 1,
        ">0.99": 0,
    }
    assert s["uncertain"] == round(1 / 3, 4)
