import json

import numpy as np

from canfl.teacher import road


def _log(path, rows):
    path.write_text("".join(f"({t:.6f}) can0 {i}#{d}\n" for t, i, d in rows), encoding="ascii")


def test_read_log_and_injection_labels(tmp_path):
    rows = [(100.0 + k * 0.01, "0D0" if k % 2 else "1A0", "1122334455667788") for k in range(20)]
    rows[11] = (rows[11][0], "0D0", "11223344556677FF")  # 區間內、ID 相同、最後一個位元組被改
    rows[3] = (rows[3][0], "0D0", "11223344556677FF")  # 區間外，不算
    _log(tmp_path / "a.log", rows)
    f = road.read_log(tmp_path / "a.log")
    assert len(f) == 20 and f.can_id[1] == 0x0D0 and f.data[0, 7] == 0x88 and (f.dlc == 8).all()
    meta = {
        "injected_aid": "0x0D0",
        "injection_data": "XXXXXXXXXXXXXXFF",
        "injection_interval": [0.1, 0.15],
    }
    m = road.injected_mask(f, meta, "max_speedometer")
    assert np.nonzero(m)[0].tolist() == [11]
    fuzz = road.injected_mask(
        f,
        {
            "injection_id": "XXX",
            "injection_data_str": "1122334455667788",
            "injection_interval": [0.095, 0.155],
        },
        "fuzzing",
    )
    assert fuzz.sum() == 5  # 區間內資料符合的：6 條裡有 5 條（第 11 條被改過）
    assert road.injected_mask(f, {"injection_interval": None}, "accelerator").all()


def test_category_and_labels():
    assert road.category("correlated_signal_attack_2_masquerade") == ("correlated_signal", True)
    assert road.category("accelerator_attack_drive_1") == ("accelerator", False)
    assert road.LABELS["masq_reverse_light_on"] == 12 and road.ATTACKS[6] == "fuzzing"


def test_paired_blocks_and_masquerade_normals(tmp_path):
    amb, att = tmp_path / "road" / "ambient", tmp_path / "road" / "attacks"
    amb.mkdir(parents=True)
    att.mkdir()
    _log(amb / "ambient_x.log", [(k * 0.5, "100", "00" * 8) for k in range(1200)])  # 600 秒
    for name in ("max_speedometer_attack_1", "max_speedometer_attack_1_masquerade"):
        _log(att / f"{name}.log", [(k * 0.5, "0D0", "00" * 7 + "FF") for k in range(500)])
    (amb / "capture_metadata.json").write_text(json.dumps({"ambient_x": {}}), encoding="utf-8")
    meta = {
        "injected_aid": "0D0",
        "injection_data": "XXXXXXXXXXXXXXFF",
        "injection_interval": [0, 250],
    }
    (att / "capture_metadata.json").write_text(
        json.dumps({"max_speedometer_attack_1": meta, "max_speedometer_attack_1_masquerade": meta}),
        encoding="utf-8",
    )
    segs = road.load_segments(tmp_path)
    blocks = road.make_blocks(segs, seed=0)
    by = {}
    for b in blocks:
        by.setdefault(segs[b["seg"]].name, []).append(b["part"])
    inj, masq = by["max_speedometer_attack_1#0"], by["max_speedometer_attack_1_masquerade#0"]
    assert inj == masq  # 同一段錄製的第 k 塊放同一邊
    assert {"test", "public", "val"} <= set(inj)  # 5 塊都有注入：測試、公開、驗證各至少一塊
    wins = road.make_windows(segs, blocks, 8)
    for w in wins:
        if segs[int(w["seg"])].name.endswith("_masquerade#0"):
            assert w["label"] != 0  # 偽裝版只留攻擊窗口
