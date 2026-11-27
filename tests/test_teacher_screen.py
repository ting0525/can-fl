import numpy as np

from canfl.teacher import screen


def test_recording_name():
    assert screen.recording("ambient_dyno_drive_basic_long#0") == "ambient_dyno_drive_basic_long"
    assert screen.recording("ambient_dyno_reverse") == "ambient_dyno_reverse"


def test_strat_pick_is_proportional_and_fixed():
    idx = np.arange(1000)
    groups = np.array(["dyno_a"] * 500 + ["dyno_b"] * 47 + ["road"] * 453)
    a = screen.strat_pick(idx, groups, 300)
    b = screen.strat_pick(idx, groups, 300)
    assert len(a) == 300 and np.array_equal(a, b) and np.all(np.diff(a) > 0)
    counts = {g: int((groups[a] == g).sum()) for g in ("dyno_a", "dyno_b", "road")}
    assert counts == {"dyno_a": 150, "dyno_b": 14, "road": 136}  # 150＋14.1＋135.9，最大餘數給 road
    assert np.array_equal(screen.strat_pick(idx[:10], groups[:10], 300), idx[:10])


def test_holdout_choice_skips_short_recordings():
    durations = {"road_long": 3700.0, "road_diag": 470.0, "d1": 1250.0, "d2": 440.0, "d3": 360.0}
    durations |= {"d4": 2100.0, "winter": 50.0, "reverse": 55.0}
    dyno = {r: not r.startswith("road") for r in durations}
    c = screen.holdout_choice(durations, dyno, seed=0)
    assert c == screen.holdout_choice(durations, dyno, seed=0)
    road = [r for r in c["test"] if r.startswith("road")]
    assert len(c["test"]) == 3 and len(road) == 1
    assert c["cal"] not in c["test"] and dyno[c["cal"]]
    assert not {"winter", "reverse"} & set(c["test"] + [c["cal"]])


def test_is_filler():
    ids = np.array([0xFFF, 0xFFF, 0x350])
    data = np.array([[0] * 8, [0, 0, 0, 0, 0, 0, 0, 1], [0] * 8], np.uint8)
    assert screen.is_filler(ids, data).tolist() == [True, False, False]


def test_window_scores_drop_and_keff():
    msg = np.array(
        [
            [1.0, 9.0, 8.0, 2.0, 7.0, 6.0, 0.5],
            [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        ]
    )
    drop = np.zeros_like(msg, bool)
    drop[0, 1] = True  # 最高的 9.0 不計
    drop[2, :] = True  # 全部不計
    s = screen.window_scores(msg, drop, k=5)
    assert np.isclose(s[0], (8 + 7 + 6 + 2 + 1) / 5)
    assert np.isclose(s[1], 1.5)  # 有效的只有 2 條，k_eff＝2
    assert np.isnan(s[2])
    assert np.isclose(screen.window_scores(msg[:1], k=5)[0], (9 + 8 + 7 + 6 + 2) / 5)


def test_dev_metrics():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, 1000)
    attack = np.concatenate([np.full(50, 10.0), rng.normal(0, 1, 50)])
    labels = np.array([1] * 50 + [6] * 50)
    m = screen.dev_metrics(normal, attack, labels, {1: "fuzzing", 6: "accelerator"})
    assert np.isclose(m["threshold"], np.percentile(normal, 99))
    assert m["per_class"]["fuzzing"]["tpr"] == 1.0 and m["per_class"]["fuzzing"]["auc"] == 1.0
    assert 0.3 < m["per_class"]["accelerator"]["auc"] < 0.7
    assert np.isclose(m["macro_tpr_no_accel"], 1.0)
    assert np.isclose(screen._auc(np.array([1.0, 2.0]), np.array([2.0, 3.0])), 0.875)
