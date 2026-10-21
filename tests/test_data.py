import numpy as np
import pytest

from canfl.data import preprocess
from canfl.data.bins import channel_names, to_bins, windows
from canfl.data.car_hacking import (
    ATTACK_FILES,
    NORMAL_FILE,
    Messages,
    load_segments,
    read_attack_csv,
    read_normal_txt,
)


def csv_row(ts, can_id, flag, dlc=8):
    return f"{ts:.6f},{can_id:04x},{dlc}," + ",".join(["00"] * dlc) + f",{flag}\r\n"


def txt_row(ts, can_id):
    data = " ".join(["00"] * 8)
    return f"Timestamp: {ts:.6f}        ID: {can_id:04x}    000    DLC: 8    {data}\n"


@pytest.fixture
def raw_dir(tmp_path):
    """縮小版的 Car-Hacking：正常檔，加上四個「攻擊段＋空檔＋共用結尾」的攻擊檔。"""
    normal = "".join(txt_row(100 + i * 0.005, 0x10 if i % 2 else 0x20) for i in range(20))
    (tmp_path / NORMAL_FILE).write_text(normal + "Timestamp: 100.100000     ", encoding="ascii")
    tail = "".join(csv_row(500 + i * 0.01, 0x10, "R") for i in range(10))
    for k, fn in enumerate(ATTACK_FILES.values()):
        t0 = 200 + 50 * k
        attack = "".join(
            csv_row(t0 + i * 0.004, 0x000 if i % 3 == 0 else 0x20, "T" if i % 3 == 0 else "R")
            for i in range(30)
        )
        (tmp_path / fn).write_bytes((attack + tail).encode("ascii"))
    return tmp_path


def test_read_attack_csv_handles_short_rows_and_crlf(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes((csv_row(1.0, 0x316, "R") + csv_row(1.001, 0x2B0, "T", dlc=2)).encode())
    m = read_attack_csv(p)
    assert m.ts.tolist() == [1.0, 1.001]
    assert m.can_id.tolist() == [0x316, 0x2B0]
    assert m.injected.tolist() == [False, True]


def test_read_attack_csv_rejects_wrong_column_count(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes(b"1.0,0316,8,00,00,R\r\n")
    with pytest.raises(ValueError):
        read_attack_csv(p)


def test_read_normal_txt_drops_truncated_last_line(tmp_path):
    p = tmp_path / "n.txt"
    p.write_text(txt_row(1.0, 0x350) + txt_row(1.01, 0x2C0) + "Timestamp: 1.02     ")
    m = read_normal_txt(p)
    assert m.can_id.tolist() == [0x350, 0x2C0]
    assert not m.injected.any()


def test_load_segments_splits_at_gaps_and_keeps_shared_tail_once(raw_dir):
    segs = load_segments(raw_dir)
    assert [s.name for s in segs] == ["normal-0", "dos-0", "shared-0", "fuzzy-0", "gear-0", "rpm-0"]
    assert [s.attack for s in segs] == ["normal", "dos", "normal", "fuzzy", "gear", "rpm"]
    shared = segs[2]
    assert shared.sources == [f"{fn}#1" for fn in ATTACK_FILES.values()]
    assert len(shared.msgs) == 10


def test_to_bins_counts_known_unknown_and_total():
    ts = np.array([0.0, 0.004, 0.009, 0.012, 0.035])
    ids = np.array([0x10, 0x20, 0x7FF, 0x10, 0x20], np.uint16)
    inj = np.array([False, False, True, False, False])
    counts, injected = to_bins(Messages(ts, ids, inj), vocab=[0x10, 0x20])
    # 通道：010、020、未知、總數；第 0 格有三筆，第 1 格一筆，第 2 格空的，第 3 格一筆
    assert counts.tolist() == [[1, 1, 1, 3], [1, 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 1]]
    assert injected.tolist() == [1, 0, 0, 0]
    assert channel_names([0x10, 0x20]) == ["010", "020", "unknown", "total"]


def test_windows_label_whole_window_or_last_bins():
    injected = np.array([1, 0, 0, 0, 0, 0, 0, 1])
    starts, n = windows(injected, length=4, stride=2)
    assert starts.tolist() == [0, 2, 4]
    assert n.tolist() == [1, 0, 1]
    _, n_last = windows(injected, length=4, stride=2, label_bins=1)
    assert n_last.tolist() == [0, 0, 1]


def test_preprocess_writes_bins_and_meta(raw_dir, tmp_path):
    out = tmp_path / "out"
    assert preprocess.main(["--raw", str(raw_dir), "--out", str(out)]) == 0
    meta, counts, injected = preprocess.load_processed(out)
    assert meta["channels"] == ["010", "020", "unknown", "total"]
    assert counts.shape == (sum(s["bins"] for s in meta["segments"]), 4)
    assert len(injected) == len(counts)
    assert injected.sum() == sum(s["injected"] for s in meta["segments"])
    # DoS 注入的 ID 0000 不在通道清單，算到未知
    dos = next(s for s in meta["segments"] if s["name"] == "dos-0")
    a = dos["bin_offset"]
    assert counts[a : a + dos["bins"], 2].sum() == dos["injected"]
