import numpy as np
import pytest

from canfl.teacher import capture


def test_tile_covers_everything():
    assert capture.tile(100, 128).tolist() == []
    assert capture.tile(256, 128).tolist() == [0, 128]
    assert capture.tile(300, 128).tolist() == [0, 128, 172]  # 最後一個貼齊結尾


def test_assemble_prefers_earlier_window():
    starts = capture.tile(300, 128)
    msg = np.stack([np.full(128, k, float) for k in range(len(starts))])
    out = capture.assemble(300, starts, msg)
    assert not np.isnan(out).any()
    assert (out[:128] == 0).all() and (out[128:256] == 1).all() and (out[256:] == 2).all()


class S:
    def __init__(self, kind):
        self.kind = kind


def test_select():
    kinds = ["normal", "fuzzing", "masq_max_speedometer", "accelerator", "reverse_light_on"]
    segs = [S(k) for k in kinds]
    assert capture.select(segs, "masq") == [2]
    assert capture.select(segs, "inj") == [1, 4]
    assert capture.select(segs, "attacks") == [1, 2, 4]
    assert capture.select(segs, "accelerator") == [3]
    with pytest.raises(ValueError):
        capture.select(segs, "x")
