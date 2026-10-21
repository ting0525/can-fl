from collections import Counter

import numpy as np
import pytest

from canfl.data.split import Block, make_split, make_windows, select

# 三個片段：正常 10 塊、DoS 26 塊（最後一塊只有半塊）、gear 30 塊；1 秒一塊 = 100 格
META = {
    "bin_s": 0.01,
    "segments": [
        {"attack": "normal", "bin_offset": 0, "bins": 1000},
        {"attack": "dos", "bin_offset": 1000, "bins": 2550},
        {"attack": "gear", "bin_offset": 3550, "bins": 3000},
    ],
}


@pytest.fixture
def blocks():
    return make_split(META, seed=0, block_s=1.0)


def test_blocks_cover_each_segment_exactly_once(blocks):
    for i, s in enumerate(META["segments"]):
        bs = sorted((b for b in blocks if b.segment == i), key=lambda b: b.start)
        assert bs[0].start == s["bin_offset"]
        assert bs[-1].end == s["bin_offset"] + s["bins"]
        assert all(a.end == b.start for a, b in zip(bs, bs[1:], strict=False))


def test_each_segment_split_20_60_20(blocks):
    for i, n in enumerate([10, 26, 30]):
        parts = Counter(b.part for b in blocks if b.segment == i)
        assert parts["public"] == round(n * 0.2)
        assert parts["test"] == round(n * 0.2)
        assert parts["local"] == n - 2 * round(n * 0.2)


def test_seed_makes_split_reproducible(blocks):
    assert make_split(META, seed=0, block_s=1.0) == blocks
    assert make_split(META, seed=1, block_s=1.0) != blocks


def test_noniid_gives_each_attack_to_one_car(blocks):
    local = [b for b in blocks if b.part == "local"]
    assert {b.car_noniid for b in local if b.segment == 0} == {4}
    assert {b.car_noniid for b in local if b.segment == 1} == {0}
    assert {b.car_noniid for b in local if b.segment == 2} == {2}
    assert all(b.car_iid is None for b in blocks if b.part != "local")


def test_iid_deals_local_blocks_evenly(blocks):
    counts = Counter(b.car_iid for b in blocks if b.part == "local")
    assert set(counts) == set(range(5))
    assert max(counts.values()) - min(counts.values()) <= 1


def test_select_merges_adjacent_blocks_and_takes_prefix_fraction():
    bs = [
        Block(0, 0, 100, "local", 0, 4),
        Block(0, 100, 200, "local", 0, 4),
        Block(0, 200, 300, "test"),
        Block(0, 300, 400, "local", 0, 4),
        Block(1, 400, 500, "local", 1, 4),
    ]
    assert select(bs, "local", "iid", 0) == [(0, 0, 200), (0, 300, 400)]
    assert select(bs, "local", "noniid", 4) == [(0, 0, 200), (0, 300, 400), (1, 400, 500)]
    # 每個片段各取最前面 10%：片段 0 共 300 格取 30 格，片段 1 共 100 格取 10 格
    assert select(bs, "local", "noniid", 4, fraction=0.1) == [(0, 0, 30), (1, 400, 410)]
    # 取的量超過第一段時，接著從下一段取
    assert select(bs, "local", "iid", 0, fraction=0.9) == [(0, 0, 200), (0, 300, 370)]


def test_make_windows_stays_inside_ranges_and_labels_last_bins():
    injected = np.zeros(40, np.int64)
    injected[5] = 1  # 在窗口 [4, 8) 裡，但不在它最後 2 格
    injected[27] = 1  # 在窗口 [24, 28) 的最後 2 格
    injected[15] = 1  # 在兩個範圍之間，不屬於任何窗口
    starts, labels = make_windows(
        [(1, 0, 10), (1, 20, 30)], injected, ["normal", "dos"], length=4, stride=4, label_bins=2
    )
    assert starts.tolist() == [0, 4, 20, 24]
    assert labels.tolist() == [0, 0, 0, 1]
