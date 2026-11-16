import numpy as np
import pytest

from canfl.teacher.text import (
    NEW,
    Frames,
    gap_token,
    lines,
    message_text,
    same_id_gaps_ms,
    segments,
    window_starts,
)


def test_same_id_gaps():
    ts = np.array([0.000, 0.001, 0.010, 0.0105, 0.020])
    ids = np.array([0x10, 0x20, 0x10, 0x20, 0x10], np.uint16)
    g = same_id_gaps_ms(ts, ids)
    assert np.isnan(g[0]) and np.isnan(g[1])
    np.testing.assert_allclose(g[2:], [10.0, 9.5, 10.0])


def test_gap_token_rounding_and_new():
    assert gap_token(np.nan) == NEW
    assert gap_token(9.5) == "10"  # 0.5 進位，不用 Python 的銀行家捨入
    assert gap_token(0.24) == "0"
    assert gap_token(10.04, decimals=1) == "10.0"
    assert gap_token(0.25, decimals=1) == "0.3"


def test_message_text_uses_dlc_bytes_only():
    data = np.array([0x05, 0x28, 0, 0, 0, 0, 0, 0], np.uint8)
    assert message_text(0x350, 2, data, 10.2) == "0350 05 28 10"
    assert message_text(0x2C0, 8, data, np.nan).endswith(" 00 new")


def test_lines_use_gaps_from_whole_stream():
    ts = np.array([0.0, 0.01, 0.02])
    f = Frames(
        ts,
        np.array([1, 1, 1], np.uint16),
        np.full(3, 1, np.uint8),
        np.zeros((3, 8), np.uint8),
        np.zeros(3, bool),
    )
    assert lines(f) == ["0001 00 new", "0001 00 10", "0001 00 10"]
    assert lines(f, idx=[2]) == ["0001 00 10"]  # 只取一條時，間隔仍照整段算


def test_windows_and_segments():
    assert window_starts(300).tolist() == [0, 128]
    assert window_starts(100).tolist() == []
    msg = [f"m{i}" for i in range(128)]
    seg = segments(msg)
    assert len(seg) == 4 and seg[1].split("\n")[0] == "m32"
    with pytest.raises(ValueError):
        segments(msg[:127])


def test_fields_ablation():
    data = np.array([5, 0x28, 0x84, 0, 0, 0, 0, 0], np.uint8)
    assert message_text(0x350, 3, data, 9.6) == "0350 05 28 84 10"
    assert message_text(0x350, 3, data, 9.6, fields="ib") == "0350 05 28 84"
    assert message_text(0x350, 3, data, 9.6, fields="ig") == "0350 10"
    assert message_text(0x350, 3, data, float("nan"), fields="i") == "0350"
    with pytest.raises(ValueError):
        message_text(0x350, 3, data, 9.6, fields="bg")
