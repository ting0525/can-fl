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


def test_injection_interval_boundary(tmp_path):
    # ROAD 的時間戳約 10 億秒，直接相減有浮點誤差：30.050109 會算成 30.0501090288，
    # 剛好在區間結束的注入報文就漏掉了（11/14 修正，correlated_signal_attack_1 第 73964 條）
    t0 = 1030000000.0
    offs = [9.19185, 9.191851, 20.0, 30.050109, 30.05011]
    rows = [(t0, "100", "00" * 8)] + [(t0 + o, "6E0", "595945450000FFFF") for o in offs]
    _log(tmp_path / "b.log", rows)
    f = road.read_log(tmp_path / "b.log")
    meta = {
        "injection_id": "0x6e0",
        "injection_data_str": "595945450000FFFF",
        "injection_interval": [9.191851, 30.050109],
    }
    assert np.nonzero(road.injected_mask(f, meta, "correlated_signal"))[0].tolist() == [2, 3, 4]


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


def test_split_v2_whole_files_and_15s_blocks(tmp_path):
    """D42：正常錄製 15 秒一塊照比例分；攻擊錄製整檔分，偽裝版跟注入版同一組，本地沒有攻擊。"""
    amb, att = tmp_path / "road" / "ambient", tmp_path / "road" / "attacks"
    amb.mkdir(parents=True)
    att.mkdir()
    _log(amb / "ambient_long.log", [(k * 0.1, "100", "00" * 8) for k in range(2000)])  # 200 秒
    _log(amb / "ambient_road.log", [(k * 0.1, "100", "00" * 8) for k in range(500)])  # 50 秒
    (amb / "capture_metadata.json").write_text(
        json.dumps({"ambient_long": {"on_dyno": True}, "ambient_road": {"on_dyno": False}}),
        encoding="utf-8",
    )
    meta = {
        "injected_aid": "0D0",
        "injection_data": "XXXXXXXXXXXXXXFF",
        "injection_interval": [2, 8],
    }
    names = {}
    for base in (
        "max_speedometer_attack_1",
        "max_speedometer_attack_2",
        "max_speedometer_attack_3",
        "max_engine_coolant_temp_attack",
    ):
        for name in (base, base + "_masquerade"):
            _log(att / f"{name}.log", [(k * 0.1, "0D0", "00" * 7 + "FF") for k in range(100)])
            names[name] = meta
    (att / "capture_metadata.json").write_text(json.dumps(names), encoding="utf-8")
    segs = road.load_segments(tmp_path)
    by = {s.name: s for s in segs}
    assert by["ambient_long#0"].dyno and not by["ambient_road#0"].dyno
    blocks = road.make_blocks(segs, seed=0, scheme="v2")
    part = {}
    for b in blocks:
        s = segs[b["seg"]]
        part.setdefault(s.name, set()).add(b["part"])
        if s.kind == "normal":
            assert s.frames.ts[b["end"] - 1] - s.frames.ts[b["start"]] < road.BLOCK_S_V2
    for name, parts in part.items():
        if not name.startswith("ambient"):
            assert len(parts) == 1  # 整檔同一組
    for k in (1, 2, 3):
        assert (
            part[f"max_speedometer_attack_{k}#0"]
            == part[f"max_speedometer_attack_{k}_masquerade#0"]
        )
    speedo = {next(iter(part[f"max_speedometer_attack_{k}#0"])) for k in (1, 2, 3)}
    assert speedo == {"test", "public", "val"}  # 3 個檔：公開 1、驗證 1、測試 1
    assert part["max_engine_coolant_temp_attack#0"] == {"test"}  # 只有 1 個檔：只進測試
    n_long = sum(segs[b["seg"]].name == "ambient_long#0" for b in blocks)
    long_parts = [b["part"] for b in blocks if segs[b["seg"]].name == "ambient_long#0"]
    assert n_long == 14 and long_parts.count("public") == 2 and long_parts.count("val") == 1
    assert long_parts.count("test") == 3  # 14 塊：round(2.1)=2、round(0.7)=1、round(2.8)=3
    wins = road.make_windows(segs, blocks, 8)
    assert not ((wins["part"] == "local") & (wins["label"] != 0)).any()  # 車上只有正常流量（D31）
    assert road.make_blocks(segs, seed=0) == road.make_blocks(segs, seed=0, scheme="v1")
