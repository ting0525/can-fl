"""四關判定的測試。全部用自己造的假分數、假訊息；只需要 numpy 和 pytest。"""

import ast
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from canfl.student import gates
from canfl.student.gates import CLEAN_COUNTS, FAIL, PASS, SEEDS, UNCLEAR, GateError

ROOT = Path(__file__).parents[1]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
NAMES = list(CLEAN_COUNTS)


def load_script():
    path = ROOT / "scripts" / "student_gates.py"
    spec = importlib.util.spec_from_file_location("student_gates", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = load_script()


def with_low(low, spread=1.0):
    """造 5 個差，讓區間下限剛好是 ``low``（平均在它上面）。"""
    d = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * spread
    return d + low + 2.776 * d.std(ddof=1) / math.sqrt(5)


# ---- 規則裡的常數 ----


def test_constants_match_the_rules():
    assert list(CLEAN_COUNTS.items()) == [
        ("correlated_signal_attack_3_masquerade", 61),
        ("max_engine_coolant_temp_attack_masquerade", 354),
        ("max_speedometer_attack_2_masquerade", 280),
        ("reverse_light_off_attack_1_masquerade", 291),
        ("reverse_light_on_attack_1_masquerade", 335),
    ]
    assert sum(CLEAN_COUNTS.values()) == gates.CLEAN_TOTAL == 1321
    assert list(gates.GATE3_FILES.values()) == [15, 129, 75, 97, 144]
    assert gates.GATE3_TOTAL == 165
    assert gates.ATTACK_TOTAL == 2004
    assert gates.FPR1_RANK == 14
    assert (gates.GATE1_MARGIN, gates.GATE4_MEAN) == (-0.01, 2.0)
    assert list(gates.GATE3_FILES) == NAMES
    assert gates.SEEDS == (0, 1, 2, 3, 4)
    assert gates.T975 == 2.776
    assert len(gates.CLASSES10) == 10


def test_attack_names_match_road():
    from canfl.teacher import road

    assert gates.ATTACKS == road.ATTACKS


def test_gates_does_not_import_torch():
    code = "import sys, canfl.student.gates; assert 'torch' not in sys.modules"
    env_path = str(ROOT / "src")
    done = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {env_path!r}); {code}"],
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("scale", gates.SCALES)
@pytest.mark.parametrize("keys", [("fill", "head"), ("fill",), ("head",)])
def test_fuse_is_the_same_as_fm_train(scale, keys):
    """fm_train 會匯入 torch，所以只把那三個函式的原始碼拿出來跑。"""
    path = ROOT / "src/canfl/student/fm_train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    want = {"percentiles", "quantile_align", "fuse"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    assert len(tree.body) == 3
    original = {"np": np}
    exec(compile(tree, str(path), "exec"), original)
    rng = np.random.default_rng(0)
    cal = {k: rng.normal(size=400).astype(np.float32) for k in keys}
    new = {k: rng.normal(1, 3, size=300).astype(np.float32) for k in keys}
    np.testing.assert_array_equal(
        gates.fuse(cal, new, scale), original["fuse"](cal, new, "max", scale)
    )


def test_fuse_refuses_mismatched_components():
    x = np.arange(10.0)
    with pytest.raises(GateError):
        gates.fuse({"fill": x, "head": x}, {"fill": x})
    with pytest.raises(GateError):
        gates.fuse({"fill": np.ones(10)}, {"fill": x})


# ---- 指標 ----


def brute_auroc(normal, attack):
    diff = np.asarray(attack)[:, None] - np.asarray(normal)[None, :]
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size


def test_auroc_by_hand():
    assert gates.auroc([1, 2, 3], [4, 5]) == 1
    assert gates.auroc([4, 5], [1, 2, 3]) == 0
    assert gates.auroc([1, 1], [1, 1, 1]) == 0.5
    # 攻擊 2：贏 1、平 2、輸 3 → 1.5；攻擊 3：贏 1、2，平 3 → 2.5；合計 4／6
    assert gates.auroc([1, 2, 3], [2, 3]) == pytest.approx(4 / 6)


@pytest.mark.parametrize("ties", [False, True])
def test_auroc_three_ways_agree(ties):
    rng = np.random.default_rng(1)
    for _ in range(20):
        normal, attack = rng.normal(size=137), rng.normal(0.7, 1, size=53)
        if ties:
            normal, attack = np.round(normal), np.round(attack)
            assert np.intersect1d(normal, attack).size
        want = brute_auroc(normal, attack)
        assert gates.auroc(normal, attack) == pytest.approx(want, abs=1e-12)
        assert gates.auroc_by_rank(normal, attack) == pytest.approx(want, abs=1e-12)


def test_alarm_is_strictly_above_the_threshold():
    assert gates.alarm_rate([1.0, 2.0, 3.0, 4.0], 2.0) == 0.5


def test_fpr1_threshold_is_the_14th_highest():
    scores = np.random.default_rng(2).permutation(1321).astype(float)
    at = gates.fpr1_threshold(scores)
    assert at == 1321 - 14
    assert (scores > at).sum() == 13


@pytest.mark.parametrize("tied", [2, 14, 15, 40, 1321])
@pytest.mark.parametrize("above", [0, 5, 12, 13])
def test_fpr1_never_exceeds_13_windows_with_ties(tied, above):
    """最高的 ``above`` 窗下面有 ``tied`` 窗同分，跨過第 14 名也不會多報。"""
    tied = min(tied, 1321 - above)
    rest = -np.arange(1.0, 1321 - above - tied + 1)
    scores = np.r_[np.arange(1.0, above + 1), np.zeros(tied), rest]
    assert len(scores) == 1321
    alarms = (scores > gates.fpr1_threshold(scores)).sum()
    assert alarms <= 13
    if above + tied >= 14:
        assert alarms == above  # 第 14 高就在同分那一群裡：整群都不算


def test_fpr1_threshold_refuses_too_few_windows():
    with pytest.raises(GateError):
        gates.fpr1_threshold(np.arange(13.0))


def test_interval_by_hand():
    ci = gates.interval([1, 2, 3, 4, 5])
    half = 2.776 * math.sqrt(2.5) / math.sqrt(5)
    assert ci["mean"] == 3
    assert ci["low"] == pytest.approx(3 - half)
    assert ci["high"] == pytest.approx(3 + half)


@pytest.mark.parametrize("bad", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, math.nan], []])
def test_interval_refuses_wrong_input(bad):
    with pytest.raises(GateError):
        gates.interval(bad)


# ---- 第一關 ----


@pytest.mark.parametrize(
    ("diffs", "want"),
    [
        ([0.001, 0.002, 0.0, 0.001, 0.002], PASS),
        ([-0.004, -0.005, -0.006, -0.005, -0.005], PASS),  # 比較差，但差不到 0.01
        ([-0.03, 0.02, -0.02, 0.03, 0.0], UNCLEAR),
        ([-0.02, -0.021, -0.019, -0.02, -0.02], FAIL),
        ([-0.05, 0.03, -0.05, 0.03, -0.02], FAIL),  # 平均 −0.012：區間很寬也是沒過
        (with_low(-0.01, 0.001), PASS),  # 區間下限剛好 −0.01
        (with_low(-0.01 - 1e-6, 0.001), UNCLEAR),
        ([-0.01] * 5, PASS),  # 平均和下限都剛好 −0.01
        ([-0.02, 0.0, -0.01, -0.02, 0.0], UNCLEAR),  # 平均剛好 −0.01，不是小於
        ([0.95 - 0.96] * 5, PASS),  # 浮點數算出來是 −0.010000000000000009
    ],
)
def test_gate1(diffs, want):
    assert gates.gate1(diffs)["verdict"] == want


# ---- 第二關 ----

UP = [0.02, 0.021, 0.019, 0.02, 0.02]
WIDE = [0.1, -0.05, 0.1, -0.05, 0.02]  # 平均 > 0，區間跨過 0
DOWN = [-0.02, -0.021, -0.019, -0.02, -0.02]


@pytest.mark.parametrize(
    ("auc", "tpr", "want"),
    [
        (UP, UP, PASS),
        (UP, WIDE, UNCLEAR),
        (WIDE, UP, UNCLEAR),
        (WIDE, WIDE, UNCLEAR),
        (DOWN, UP, FAIL),
        (UP, DOWN, FAIL),
        (WIDE, DOWN, FAIL),
        (with_low(0.0, 0.01), UP, UNCLEAR),  # 下限剛好 0：要大於 0 才算過
        (UP, with_low(0.0, 0.01), UNCLEAR),
        (with_low(1e-6, 0.01), with_low(1e-6, 0.01), PASS),
        ([0.0] * 5, UP, FAIL),  # 平均剛好 0
        (UP, [-0.02, 0.02, -0.01, 0.01, 0.0], FAIL),
    ],
)
def test_gate2(auc, tpr, want):
    assert gates.gate2(auc, tpr)["verdict"] == want


# ---- 第三關 ----


def spread(total):
    """把總窗數分給 5 個種子，故意不平均。"""
    return [0, total // 2, total - total // 2, 0, 0]


def alarms(*totals):
    return {n: spread(t) for n, t in zip(NAMES, totals, strict=True)}


def test_gate3_total_boundary():
    at = gates.gate3(alarms(10, 60, 30, 30, 35), UP)
    assert (at["a"]["total"]["sum"], at["verdict"]) == (165, PASS)
    over = gates.gate3(alarms(10, 60, 30, 30, 36), UP)
    assert (over["a"]["total"]["sum"], over["verdict"]) == (166, FAIL)
    assert (over["a"]["verdict"], over["b"]["verdict"]) == (FAIL, PASS)
    assert all(v["ok"] for v in over["a"]["files"].values())


@pytest.mark.parametrize(("i", "limit"), list(enumerate((15, 129, 75, 97, 144))))
def test_gate3_each_file_boundary(i, limit):
    totals = [0] * 5
    totals[i] = limit
    assert gates.gate3(alarms(*totals), UP)["verdict"] == PASS
    totals[i] = limit + 1
    result = gates.gate3(alarms(*totals), UP)
    assert result["verdict"] == FAIL
    assert result["a"]["total"]["ok"]  # 只有這一檔超過，總數沒有
    assert [v["ok"] for v in result["a"]["files"].values()] == [k != i for k in range(5)]


@pytest.mark.parametrize(
    ("diffs", "want"),
    [
        (UP, PASS),
        (WIDE, FAIL),  # 平均比較好但不明顯：第三關沒有「分不出來」
        (DOWN, FAIL),
        ([0.0] * 5, FAIL),
        (with_low(0.0, 0.01), FAIL),  # 下限剛好 0
        (with_low(1e-6, 0.01), PASS),
    ],
)
def test_gate3_part_b(diffs, want):
    result = gates.gate3(alarms(0, 0, 0, 0, 0), diffs)
    assert result["a"]["verdict"] == PASS
    assert result["verdict"] == result["b"]["verdict"] == want


@pytest.mark.parametrize(
    "bad", [[1, 1, 1, 1], [1, 1, 1, 1, 1.0], [-1, 0, 0, 0, 0], [62, 0, 0, 0, 0]]
)
def test_gate3_refuses_wrong_counts(bad):
    with pytest.raises(GateError):
        gates.gate3(alarms(0, 0, 0, 0, 0) | {NAMES[0]: bad}, UP)


def test_gate3_refuses_missing_file():
    files = alarms(0, 0, 0, 0, 0)
    files.pop(NAMES[0])
    with pytest.raises(GateError):
        gates.gate3(files, UP)


# ---- 第四關 ----


def windows_pp(*n):
    return [100 * k / 1321 for k in n]


@pytest.mark.parametrize(
    ("diffs", "want"),
    [
        (windows_pp(1, 2, 2, 2, 3), PASS),
        (windows_pp(1, 2, 2, 2, 8), PASS),
        ([3, 8, 13, 8, 8], FAIL),
        ([0.5, -0.3, 0.2, -0.1, 0.4], PASS),
        ([1.4, 1.5, 1.6, 1.5, 1.5], PASS),  # 區間整個在 0 以上，但只看平均
        ([2.0] * 5, PASS),
        ([2, -4, 8, 0, 4], PASS),  # 平均剛好 2
        ([2.01] * 5, FAIL),
        ([2.05, -4, 8, 0, 4], FAIL),  # 平均 2.01，波動大也一樣沒過
        ([-4, 9, 2, 10, 3], FAIL),
    ],
)
def test_gate4(diffs, want):
    assert gates.gate4(diffs)["verdict"] == want


def test_gate4_more_false_alarms_never_turn_fail_into_pass():
    rng = np.random.default_rng(3)
    for _ in range(300):
        base = rng.integers(-20, 80, size=5)
        more = base.copy()
        more[rng.integers(5)] += rng.integers(1, 200)
        if gates.gate4(windows_pp(*base))["verdict"] == FAIL:
            assert gates.gate4(windows_pp(*more))["verdict"] == FAIL


# ---- 下一步、可以定案、可以說夠用 ----

COMBINATIONS = [
    dict(zip(gates.PARTS, v, strict=True))
    for v in itertools.product(*[(PASS, UNCLEAR, FAIL)] * 2, *[(PASS, FAIL)] * 3)
]
UNCHANGED = {"reopen": 24, "revise_once": 44, "keep_provisional": 3, "finalize": 1}
CHANGED = {"reopen": 64, "ask_professor": 4, "keep_provisional": 3, "finalize": 1}


@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize(("changed", "want"), [(False, UNCHANGED), (True, CHANGED)])
def test_next_step_counts_over_72_combinations(changed, reopened, want):
    assert len(COMBINATIONS) == 72
    got = Counter(gates.decide(v, changed, reopened)["next_step"]["action"] for v in COMBINATIONS)
    want = dict(want)
    want["drop_teacher" if reopened else "reopen_teacher"] = want.pop("reopen")
    assert got == want


@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_every_combination_matches_exactly_one_written_rule(changed, reopened):
    """把原文的步驟各寫成一個完整條件：每種組合剛好符合一條，而且就是程式給的那條。"""
    for v in COMBINATIONS:
        g1, g2, g3a, g3b, g4 = v.values()
        ok1 = g1 != FAIL
        again = g1 == FAIL or (changed and FAIL in (g2, g3b, g4))
        rules = {
            "reopen_teacher": again and not reopened,
            "drop_teacher": again and reopened,
            "revise_once": not changed and ok1 and FAIL in (g2, g3a, g3b, g4),
            "ask_professor": changed and ok1 and FAIL not in (g2, g3b, g4) and g3a == FAIL,
            "keep_provisional": FAIL not in v.values() and UNCLEAR in v.values(),
            "finalize": set(v.values()) == {PASS},
        }
        got = gates.decide(v, changed, reopened)
        assert [k for k, hit in rules.items() if hit] == [got["next_step"]["action"]]
        assert got["good_enough"] == (set(v.values()) == {PASS})


@pytest.mark.parametrize("reopened", [False, True])
def test_can_finalize_only_in_the_written_cases(reopened):
    def cases(changed, answer):
        return [
            tuple(v.values())
            for v in COMBINATIONS
            if gates.decide(v, changed, reopened)["can_finalize"] == answer
        ]

    only_3a = [(PASS, PASS, FAIL, PASS, PASS)]
    for changed, if_agreed in ((False, []), (True, only_3a)):
        assert cases(changed, "可以") == [(PASS,) * 5]
        assert cases(changed, "教授同意例外才可以") == if_agreed
        assert len(cases(changed, "不可以")) == 71 - len(if_agreed)


def test_exceptions_needed():
    """只有兩種例外，而且只在請教授決定、維持暫定版的時候才列。"""
    unclear, third = gates.EXCEPTION_UNCLEAR, gates.EXCEPTION_GATE3A
    for changed, reopened, v in itertools.product((False, True), (False, True), COMBINATIONS):
        step = gates.decide(v, changed, reopened)["next_step"]
        want = []
        if step["action"] in ("ask_professor", "keep_provisional"):
            want += [unclear] * (UNCLEAR in (v["gate1"], v["gate2"]))
            want += [third] * (v["gate3a"] == FAIL)
            assert want
        assert step["exceptions"] == want
        if not want:
            assert step["if_refused"] is None
        else:
            assert "拿掉" in step["if_refused"]
            assert ("由教授選" in step["if_refused"]) == (not reopened)
    both = dict(zip(gates.PARTS, (PASS, UNCLEAR, FAIL, PASS, PASS), strict=True))
    assert gates.decide(both, True, False)["next_step"]["exceptions"] == [unclear, third]


def test_decide_refuses_wrong_input():
    good = dict.fromkeys(gates.PARTS, PASS)
    for parts, changed, reopened in (
        (good, "no", False),
        (good, False, None),
        ({"gate1": PASS}, False, False),
        (good | {"gate3": PASS}, False, False),
        (good | {"gate1": "pass"}, False, False),
        (good | {"gate3a": UNCLEAR}, False, False),
        (good | {"gate4": UNCLEAR}, True, False),
    ):
        with pytest.raises(GateError):
            gates.decide(parts, changed, reopened)


# ---- windows：假的 ROAD ----


def fake_road(tmp_path, change=None):
    """假的 raw 資料夾（只有 metadata）加訊息快取。檔名和 ROAD 一樣，內容是造的。"""
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    for part in ("ambient", "attacks"):
        (raw / "road" / part).mkdir(parents=True)
    cache.mkdir()
    kinds = ("correlated_signal", "fuzzing", "max_speedometer")
    kinds += ("reverse_light_off", "reverse_light_on")
    names = [f"{k}_attack_{i}" for k in kinds for i in (1, 2, 3)]
    names += ["max_engine_coolant_temp_attack"]
    names += [n + "_masquerade" for n in names if not n.startswith("fuzzing")]
    names += [f"accelerator_attack_{w}_{i}" for w in ("drive", "reverse") for i in (1, 2)]
    meta = {}
    for name in names:
        want = CLEAN_COUNTS.get(name, 2) + (change or {}).get(name, 0)
        n = 128 * (want + 12) + 50
        ts = 1000.0 + np.arange(n) * 0.001
        # 第 want 窗（從 1 數）最後一條再過 1.05 秒開始注入；下一窗只早 0.92 秒
        start = round((128 * want - 1) * 0.001 + 1.05, 6)
        ids = np.where(np.arange(n) % 10 == 0, 0xD0, 0x100).astype(np.uint16)
        np.savez(
            cache / f"{name}.npz",
            ts=ts,
            can_id=ids,
            dlc=np.full(n, 8, np.uint8),
            data=np.zeros((n, 8), np.uint8),
            injected=np.zeros(n, bool),
        )
        meta[name] = {"injection_id": "0xD0", "injection_interval": [start, start + 0.3]}
        meta[name] |= {"injection_data_str": "XXXXXXXXXXXXXXXX", "on_dyno": True}
        if name.startswith("accelerator"):
            meta[name] |= {"injection_id": None, "injection_interval": None}
    (raw / "road/ambient/capture_metadata.json").write_text("{}", encoding="utf-8")
    text = json.dumps(meta)
    (raw / "road/attacks/capture_metadata.json").write_text(text, encoding="utf-8")
    return raw, cache, meta


def test_windows_end_to_end(tmp_path):
    """檔名和每類檔數跟 ROAD 一樣時，v2 切分的測試組偽裝檔剛好是規則寫的 5 個。"""
    raw, cache, meta = fake_road(tmp_path)
    out = tmp_path / "clean.npz"
    argv = ["windows", "--raw", str(raw), "--cache", str(cache), "--out", str(out)]
    cli.main(argv)
    found = cli.load_clean(out)
    assert {n: len(v["index"]) for n, v in found.items()} == CLEAN_COUNTS
    for name, v in found.items():
        assert v["start"] == meta[name]["injection_interval"][0]
        assert v["total"] == CLEAN_COUNTS[name] + 12 + 1  # 最後多一個貼齊結尾的窗
    with pytest.raises(SystemExit, match="不覆蓋"):
        cli.main(argv)


@pytest.mark.parametrize("delta", [-1, 1])
def test_windows_stops_when_a_count_is_off_by_one(tmp_path, delta):
    raw, cache, _ = fake_road(tmp_path, {NAMES[2]: delta})
    out = tmp_path / "clean.npz"
    with pytest.raises(SystemExit, match=NAMES[2]):
        cli.main(["windows", "--raw", str(raw), "--cache", str(cache), "--out", str(out)])
    assert not out.exists()


def test_clean_window_needs_one_second_and_no_injection():
    ts = 50.0 + np.arange(128 * 6) * 0.01
    injected = np.zeros(len(ts), bool)
    # 每窗 1.28 秒，最後一條在 1.27、2.55、3.83 秒…；注入在 4.5 秒開始 → 前 2 窗
    index, total = cli.clean_windows(ts, injected, 4.5)
    assert (index.tolist(), total) == ([0, 1], 6)
    # 早剛好 1 秒不算，多一點點才算（用沒有誤差的數字）
    ts = np.arange(256) * 0.25  # 第 0 窗最後一條在 31.75 秒
    clean = np.zeros(256, bool)
    assert cli.clean_windows(ts, clean, 32.75)[0].tolist() == []
    assert cli.clean_windows(ts, clean, 32.76)[0].tolist() == [0]
    ts = 50.0 + np.arange(128 * 6) * 0.01
    injected[130] = True
    assert cli.clean_windows(ts, injected, 4.5)[0].tolist() == [0]


# ---- judge：假的打分資料夾 ----

SHIFT = {"S1+score": 4.0, "C": 3.9, "S1": 1.0, "main": 3.0, "tables": 2.0, "lookup": 2.5}
EXTRA = 12


class Fake:
    """一整套假輸入。測試先改內容（``runs``、``groups``…），再呼叫 ``judge``。"""

    def __init__(self, tmp_path):
        self.dir = tmp_path
        rng = np.random.default_rng(7)
        # 1,000 正常、冷卻液 2 × 43、其他 10 類合計 2,004（每類數量故意不同）
        sizes = dict.fromkeys(range(1, 13), 200) | {0: 1000, 2: 43, 9: 43, 6: 254, 7: 150}
        self.label = np.repeat(list(sizes), list(sizes.values()))
        self.windows = {
            "test_uid": np.arange(5000, 8090),
            "test_label": self.label.astype(np.int8),
            "dev_uid": np.arange(100),
            "cal_a_recording": np.full(500, "a"),
            "cal_b_recording": np.full(500, "a"),
        }
        self.clean = {"window": np.array(128), "margin_s": np.array(1.0)}
        for name, n in CLEAN_COUNTS.items():
            self.clean[f"{name}|index"] = np.arange(n)
            self.clean[f"{name}|start"] = np.array(30.0)
            self.clean[f"{name}|count"] = np.array(n)
            self.clean[f"{name}|total"] = np.array(n + EXTRA)
        self.runs, self.info, self.groups = {}, {}, {}
        for group, shift in SHIFT.items():
            comps = {"S1": ["fill"], "lookup": ["head"]}.get(group, ["fill", "head"])
            seeds = [0] if group == "lookup" else SEEDS
            rows = []
            for s in seeds:
                run = f"new/{group}-M-s{s}"
                z = {}
                for c in comps:
                    z[f"cal_a|{c}"] = rng.normal(size=500)
                    z[f"cal_b|{c}"] = rng.normal(size=500)
                    z[f"test|{c}"] = rng.normal(size=3090) + shift * (self.label > 0)
                    for name, n in CLEAN_COUNTS.items():
                        # 攻擊開始後的窗分數很高：取錯窗，誤報率會馬上爆掉
                        x = np.r_[rng.normal(size=n), np.full(EXTRA, 50.0)]
                        z[f"rec|{name}|{c}"] = x
                self.runs[run] = {k: v.astype(np.float32) for k, v in z.items()}
                self.info[run] = {"group": group, "size": "M", "seed": s, "held_family": None}
                rows.append({"seed": s, "run": run})
            self.groups[group] = {"runs": rows}
        self.groups["tables"]["scores"] = ["fill", "head"]
        self.groups["lookup"] = {
            "scores": ["head"],
            "no_seed": True,
            "runs": [{"run": "new/lookup-M-s0"}],
        }
        self.gates = {"teacher": "S1+score", "labels": "C", "none": "S1"}
        self.smoke = False
        self.out = tmp_path / "out"
        self.second = ()  # 這些 run 放到第二個打分資料夾
        self.second_windows = self.windows
        self.saved = None  # 改 scores.json 內容的函式；None 就不寫這個檔（像 12/19 的資料夾）

    def judge(self, *extra, commit=COMMIT, groups_text=None, changed="no", reopened="no"):
        dirs = [self.dir / "eval"] + [self.dir / "eval2"] * bool(self.second)
        self.dir.mkdir(exist_ok=True)
        np.savez(self.dir / "clean.npz", **self.clean)
        for ev, windows in zip(dirs, (self.windows, self.second_windows), strict=False):
            runs = [r for r in self.runs if (r in self.second) == (ev.name == "eval2")]
            (ev / "scores").mkdir(parents=True)
            np.savez(ev / "windows.npz", **windows)
            for run in runs:
                np.savez(ev / "scores" / f"{run.replace('/', '__')}.npz", **self.runs[run])
            if self.saved and ev.name == "eval":
                saved = {r: cli.sha(ev / "scores" / f"{r.replace('/', '__')}.npz") for r in runs}
                self.saved(saved)
                (ev / "scores.json").write_text(json.dumps(saved), encoding="utf-8")
            if self.info is not None:
                info = {r: self.info[r] for r in runs}
                text = json.dumps({"smoke": self.smoke, "runs": info})
                (ev / "result.json").write_text(text, encoding="utf-8")
        text = groups_text or json.dumps(
            {"gates": self.gates, "groups": self.groups}, ensure_ascii=False
        )
        (self.dir / "groups.json").write_text(text, encoding="utf-8")
        argv = ["judge", "--eval-dir", *map(str, dirs), "--clean", str(self.dir / "clean.npz")]
        argv += ["--groups", str(self.dir / "groups.json"), "--standard-commit", commit]
        argv += ["--student-changed", changed, "--teacher-reopened", reopened]
        cli.main([*argv, "--out", str(self.out), *extra])
        return json.loads((self.out / "result.json").read_text(encoding="utf-8"))

    def stops(self, match, *extra, **kw):
        with pytest.raises(SystemExit, match=match):
            self.judge(*extra, **kw)
        assert not self.out.exists()  # 停下來就什麼都不寫


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def by_hand(z, label):
    """跟 gates.py 分開寫的算法，用來核對整條流程。"""
    comps = [c for c in ("fill", "head") if f"cal_a|{c}" in z]

    def fused(get):
        cols = []
        for c in comps:
            a = z[f"cal_a|{c}"].astype(float)
            lo, hi = np.percentile(a, [50, 99])
            cols.append((get(c).astype(float) - lo) / (hi - lo))
        return np.max(cols, axis=0)

    files = [fused(lambda c, f=f, n=n: z[f"rec|{f}|{c}"][:n]) for f, n in CLEAN_COUNTS.items()]
    normal = np.concatenate(files)
    test = fused(lambda c: z[f"test|{c}"])
    own = np.percentile(fused(lambda c: z[f"cal_b|{c}"]), 99)
    at1 = sorted(normal, reverse=True)[13]
    ten_mask = (label > 0) & (label != 2) & (label != 9)
    ten = [k for k in range(1, 13) if k not in (2, 9)]
    return {
        "auroc10": np.mean([brute_auroc(normal, test[label == k]) for k in ten]),
        "tpr10_at_fpr1": np.mean([(test[label == k] > at1).mean() for k in ten]),
        "tpr_pooled_at_fpr1": (test[ten_mask] > at1).mean(),
        "auroc_pooled": brute_auroc(normal, test[ten_mask]),
        "tpr10_own": np.mean([(test[label == k] > own).mean() for k in ten]),
        "tpr_pooled_own": (test[ten_mask] > own).mean(),
        "fpr_own": (normal > own).mean(),
        "files": [(f > own).mean() for f in files],
        "alarms": [int((f > own).sum()) for f in files],
    }


def test_judge_end_to_end(fake):
    r = fake.judge()
    hand = {}
    for g in SHIFT:
        for key, row in r["metrics"]["q_align"][g].items():
            seed = 0 if key == "no_seed" else int(key)
            h = hand[g, seed] = by_hand(fake.runs[f"new/{g}-M-s{seed}"], fake.label)
            for k in set(h) - {"files", "alarms"}:
                assert row[k] == pytest.approx(h[k], abs=1e-12)
            assert list(row["fpr_own_by_file"].values()) == pytest.approx(h["files"])
            assert list(row["false_alarms_own_by_file"].values()) == h["alarms"]
            assert row["actual_fpr_at_fpr1"] == 13 / 1321
    v = r["verdict"]
    d = [hand["S1+score", s]["tpr10_own"] - hand["S1", s]["tpr10_own"] for s in SEEDS]
    assert v["gate3"]["b"]["tpr10_own"]["diffs"] == pytest.approx(d, abs=1e-12)
    for gate, key, other, k in (
        ("gate1", "auroc10", "C", 1),
        ("gate2", "auroc10", "S1", 1),
        ("gate2", "tpr10_at_fpr1", "S1", 1),
        ("gate4", "fpr_pp", "C", 100),
    ):
        name = "fpr_own" if key == "fpr_pp" else key
        d = [k * (hand["S1+score", s][name] - hand[other, s][name]) for s in SEEDS]
        assert v[gate][key]["diffs"] == pytest.approx(d, abs=1e-10)
        half = 2.776 * np.std(d, ddof=1) / 5**0.5
        assert v[gate][key]["low"] == pytest.approx(np.mean(d) - half, abs=1e-10)
    by_file = np.sum([hand["S1+score", s]["alarms"] for s in SEEDS], axis=0)
    assert [f["sum"] for f in v["gate3"]["a"]["files"].values()] == by_file.tolist()
    assert v["gate3"]["a"]["total"]["sum"] == by_file.sum()
    assert v["next_step"]["action"] == "finalize"
    assert sum(r["attack_windows"].values()) == 2004
    assert [v[g]["verdict"] for g in ("gate1", "gate2", "gate3", "gate4")] == [PASS] * 4
    assert v["can_finalize"] == "可以" and v["good_enough"]
    assert r["standard_commit"] == COMMIT
    assert set(r["metrics"]) == set(gates.SCALES)
    # 並列的組有同樣的數字；沒有種子的組不算配對差
    assert set(r["teacher_minus_other"]["q_align"]) == {"C", "S1", "main", "tables"}
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert "學生模型的做法還沒改過，老師模型還沒重開過" in page and "下一步：**定案" in page
    assert COMMIT in page and "可以說夠用（第一到第四關都過）：**是**" in page
    assert "`tables`" in page and "`lookup`" in page
    widths = [line.count("|") for line in page.splitlines()]
    for a, b in zip(widths, widths[1:], strict=False):  # 同一張表每列欄數相同
        assert a == b or 0 in (a, b)


def test_side_groups_do_not_change_the_verdict(fake):
    both = fake.judge()["verdict"]
    second = Fake(fake.dir / "again")
    second.groups = {g: second.groups[g] for g in ("S1+score", "C", "S1")}
    alone = second.judge()
    assert alone["verdict"] == both
    assert alone["missing_side_group"] == ["main"]
    page = (second.out / "README.md").read_text(encoding="utf-8")
    assert "沒有給並列的組 main" in page


def test_high_false_alarms_fail_gates_3_and_4(fake):
    for s in SEEDS:
        z = fake.runs[f"new/S1+score-M-s{s}"]
        for c in ("fill", "head"):
            z[f"rec|{NAMES[4]}|{c}"][:40] = 6.0  # 335 窗裡至少 40 窗誤報
    v = fake.judge()["verdict"]
    assert v["gate3"]["verdict"] == v["gate4"]["verdict"] == FAIL
    assert not v["gate3"]["a"]["files"][NAMES[4]]["ok"]
    assert v["can_finalize"] == "不可以" and not v["good_enough"]


@pytest.mark.parametrize(
    ("changed", "reopened", "action"),
    [
        ("no", "no", "revise_once"),
        ("yes", "no", "reopen_teacher"),
        ("no", "yes", "revise_once"),
        ("yes", "yes", "drop_teacher"),
    ],
)
def test_real_threshold_catches_nothing(fake, changed, reopened, action):
    """原本門檻高到一個攻擊都抓不到、也完全不誤報：第三關乙沒過，而且不能申請例外。"""
    for s in SEEDS:
        for c in ("fill", "head"):
            fake.runs[f"new/S1+score-M-s{s}"][f"cal_b|{c}"][:] = 1000.0
    r = fake.judge(changed=changed, reopened=reopened)
    v = r["verdict"]
    for row in r["metrics"]["q_align"]["S1+score"].values():
        assert row["tpr10_own"] == row["tpr_pooled_own"] == row["fpr_own"] == 0
    assert [v[g]["verdict"] for g in gates.GATES] == [PASS, PASS, FAIL, PASS]
    assert (v["gate3"]["a"]["verdict"], v["gate3"]["b"]["verdict"]) == (PASS, FAIL)
    assert v["can_finalize"] == "不可以" and not v["good_enough"]
    assert v["next_step"]["action"] == action
    assert v["next_step"]["exceptions"] == []
    assert (r["student_changed"], r["teacher_reopened"]) == (changed == "yes", reopened == "yes")
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert f"下一步：**{v['next_step']['text']}**" in page
    assert "甲 **過**、乙 **沒過** → **沒過**" in page
    assert "要教授同意的例外" not in page


def test_only_gate3a_fails_after_the_student_was_changed(fake):
    """C 也一樣多報，所以第四關過：可以定案，不能說夠用，要請教授決定例外。"""
    for g, s in itertools.product(("S1+score", "C"), SEEDS):
        for c in ("fill", "head"):
            fake.runs[f"new/{g}-M-s{s}"][f"rec|{NAMES[0]}|{c}"][:20] = 2.9
    v = fake.judge(changed="yes")["verdict"]
    assert [v["gate3"][k]["verdict"] for k in ("a", "b")] == [FAIL, PASS]
    assert v["next_step"]["action"] == "ask_professor"
    assert v["can_finalize"] == "教授同意例外才可以" and not v["good_enough"]
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert gates.EXCEPTION_GATE3A in page
    assert "就重開老師模型，或拿掉它，由教授選" in page


# ---- 舊的和新的兩個打分資料夾 ----

NEW_SEEDS = [f"new/{g}-M-s{s}" for g in ("S1+score", "C", "S1", "main") for s in (3, 4)]


def test_two_eval_dirs_give_the_same_result(fake):
    one = fake.judge()
    second = Fake(fake.dir / "again")
    second.second = NEW_SEEDS
    two = second.judge()
    assert (two["verdict"], two["metrics"]) == (one["verdict"], one["metrics"])


def test_stops_when_the_two_dirs_have_different_windows(fake):
    fake.second = NEW_SEEDS
    uid = fake.windows["test_uid"].copy()
    uid[[0, 1]] = uid[[1, 0]]
    fake.second_windows = fake.windows | {"test_uid": uid}
    fake.stops("windows.npz 不一樣.*test_uid")


def test_stops_when_a_run_is_in_both_dirs(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name / "scores").mkdir(parents=True)
        (tmp_path / name / "scores" / "x.npz").touch()
    with pytest.raises(GateError, match="好幾個"):
        cli.find_run([tmp_path / "old", tmp_path / "new"], "x")


# ---- 弄壞輸入，都要停 ----


@pytest.mark.parametrize(("old", "new"), [(0, 6), (6, 0), (2, 6)])
def test_stops_when_attack_windows_are_not_2004(fake, old, new):
    label = fake.windows["test_label"]
    label[np.flatnonzero(label == old)[0]] = new
    fake.stops("2004")


@pytest.mark.parametrize("group", ["S1+score", "C", "S1", "main", "tables"])
def test_stops_on_missing_seed(fake, group):
    fake.groups[group]["runs"].pop(2)
    fake.stops("少了': \\[2\\]")


def test_stops_on_extra_seed(fake):
    fake.groups["S1+score"]["runs"].append({"seed": 5, "run": "new/S1+score-M-s5"})
    fake.stops("多了': \\[5\\]")


def test_stops_on_repeated_seed(fake):
    fake.groups["C"]["runs"][3]["seed"] = 1
    fake.stops("重複': \\[1\\]")


def test_stops_on_seed_that_is_not_an_integer(fake):
    fake.groups["C"]["runs"][1]["seed"] = True
    fake.stops("整數")


def test_stops_on_run_used_twice(fake):
    fake.groups["C"]["runs"][0]["run"] = "new__S1+score-M-s0"
    fake.stops("用了兩次")


def test_stops_on_copied_score_file(fake):
    fake.runs["new/S1+score-M-s1"] = fake.runs["new/S1+score-M-s0"]
    fake.stops("一模一樣")


def test_stops_when_seeds_are_swapped(fake):
    rows = fake.groups["S1+score"]["runs"]
    rows[0]["run"], rows[1]["run"] = rows[1]["run"], rows[0]["run"]
    fake.stops("種子")


@pytest.mark.parametrize("group", ["S1+score", "C", "S1"])
def test_stops_on_missing_judged_group(fake, group):
    del fake.groups[group]
    fake.stops("少了要判定的組")


def test_stops_on_duplicate_key_in_json(fake):
    main = json.dumps(fake.groups["S1+score"])
    text = f'{{"groups": {{"S1+score": {main}, "S1+score": {main}}}}}'
    fake.stops("重複的鍵", groups_text=text)


def test_stops_on_missing_score_file(fake):
    del fake.runs["new/S1+score-M-s4"]
    fake.stops("找不到")


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize(
    "key", ["cal_a|fill", "cal_b|head", "test|head", f"rec|{NAMES[0]}|fill", "dev|fill"]
)
def test_stops_on_nan(fake, key, bad):
    z = fake.runs["new/S1+score-M-s3"]
    z.setdefault(key, np.zeros(9, np.float32))[3] = bad
    fake.stops("NaN")


@pytest.mark.parametrize("key", ["cal_a|fill", "cal_b|fill", "test|fill", f"rec|{NAMES[1]}|fill"])
@pytest.mark.parametrize("delta", [-1, 1])
def test_stops_on_score_length_off_by_one(fake, key, delta):
    z = fake.runs["new/S1-M-s0"]
    z[key] = z[key][:-1] if delta < 0 else np.r_[z[key], z[key][:1]]
    fake.stops("窗，收到")


@pytest.mark.parametrize("part", ["cal_a", "cal_b", "test", f"rec|{NAMES[3]}"])
@pytest.mark.parametrize("comp", ["fill", "head"])
def test_stops_on_missing_component(fake, part, comp):
    del fake.runs["new/C-M-s2"][f"{part}|{comp}"]
    fake.stops("應該有")


def test_stops_when_s1_has_a_head(fake):
    z = fake.runs["new/S1-M-s2"]
    z |= {k.replace("fill", "head"): v for k, v in list(z.items())}
    fake.stops("應該有")


@pytest.mark.parametrize("delta", [-1, 1])
def test_stops_on_clean_count_off_by_one(fake, delta):
    n = CLEAN_COUNTS[NAMES[0]] + delta
    fake.clean[f"{NAMES[0]}|index"] = np.arange(n)
    fake.clean[f"{NAMES[0]}|count"] = np.array(n)
    fake.stops("要 61 個")


def test_stops_on_shifted_clean_index(fake):
    fake.clean[f"{NAMES[0]}|index"] = np.arange(1, 62)
    fake.stops("連續")


def test_stops_on_wrong_test_size(fake):
    fake.windows["test_label"] = fake.windows["test_label"][:-1]
    fake.stops("3090")


def test_stops_on_missing_attack_class(fake):
    label = fake.windows["test_label"]
    label[label == 7] = 6
    fake.stops("accelerator")


def test_stops_on_smoke_output(fake):
    fake.smoke = True
    fake.stops("smoke")


def test_stops_when_test_slot_holds_development_windows(fake):
    fake.windows["dev_uid"] = fake.windows["test_uid"]
    fake.stops("dev")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"group": "C"}, "組，JSON"),
        ({"seed": 1}, "種子"),
        ({"held_family": "fuzzing"}, "fuzzing"),
        ({"size": "S"}, "大小不一樣"),
    ],
)
def test_stops_when_eval_record_disagrees(fake, change, match):
    fake.info["new/S1+score-M-s0"] |= change
    fake.stops(match)


def test_eval_record_can_only_be_skipped_openly(fake):
    fake.info = None
    fake.stops("result.json")
    (fake.dir / "again").mkdir()
    second = Fake(fake.dir / "again")
    second.info = None
    r = second.judge("--no-eval-result")
    assert r["checked_against_eval_result"] is False
    assert "--no-eval-result" in (second.out / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("commit", ["", "abc1234", "G" * 40])
def test_stops_on_bad_commit(fake, commit):
    fake.stops("40 碼", commit=commit)


@pytest.mark.parametrize(
    "missing", ["--standard-commit", "--student-changed", "--teacher-reopened"]
)
def test_commit_and_state_are_required(missing):
    given = {"--eval-dir": "x", "--clean": "x", "--groups": "x", "--out": "x"}
    given |= {"--standard-commit": COMMIT, "--student-changed": "no", "--teacher-reopened": "no"}
    del given[missing]
    with pytest.raises(SystemExit) as e:
        cli.main(["judge", *itertools.chain(*given.items())])
    assert e.value.code == 2


def test_state_must_be_yes_or_no(fake):
    with pytest.raises(SystemExit) as e:
        fake.judge(changed="maybe")
    assert e.value.code == 2
    assert not fake.out.exists()


def test_does_not_overwrite(fake):
    fake.out.mkdir()
    with pytest.raises(SystemExit, match="不覆蓋"):
        fake.judge()
    assert not list(fake.out.iterdir())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda saved, run: saved.update({run: "0" * 64}), "sha256 不一樣"),
        (lambda saved, run: saved.pop(run), "沒有記錄"),
    ],
)
def test_stops_when_a_score_file_is_not_the_recorded_one(fake, change, match):
    fake.saved = lambda saved: change(saved, "new/S1+score-M-s0")
    fake.stops(match)


def test_says_which_folders_have_recorded_sha(fake):
    """新的資料夾有 scores.json，舊的沒有。"""
    fake.second = tuple(r for r in fake.runs if r.endswith("s0"))
    fake.saved = lambda saved: None
    r = fake.judge()
    new, old = ((fake.dir / d).as_posix() for d in ("eval", "eval2"))
    assert r["checked_against_scores_json"] == {new: True, old: False}
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert f"- `{new}`：用到的分數檔都跟 `scores.json` 記的 sha256 一樣。" in page
    assert f"- `{old}`：沒有 sha256 紀錄可以核對。" in page


def test_a_retest_folder_must_have_its_records(tmp_path):
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(GateError, match="scores.json 不見了"):
        cli.load_saved_sha([tmp_path])


# ---- 三組角色從設定檔讀 ----


def test_roles_are_written_in_the_output(fake, capsys):
    r = fake.judge()
    said = "老師模型教＝`S1+score`；真實標籤教＝`C`；只練填空＝`S1`"
    assert r["roles"] == fake.gates
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    assert said in page and said in capsys.readouterr().out
    assert "| 第一關 | `S1+score` 減 `C`，10 類 AUROC |" in page


def test_roles_follow_the_file(fake):
    """把 main 寫成老師模型教，比的就是 main；S1+score 變成只報。"""
    fake.gates["teacher"] = "main"
    r = fake.judge()
    rows = r["metrics"]["q_align"]
    want = [rows["main"][str(s)]["auroc10"] - rows["C"][str(s)]["auroc10"] for s in SEEDS]
    assert r["verdict"]["gate1"]["auroc10"]["diffs"] == pytest.approx(want, abs=1e-12)
    assert list(r["report_only"]) == ["S1+score"]


def test_stops_without_gates(fake):
    text = json.dumps({"groups": fake.groups})
    fake.stops("最外層要剛好是 gates 和 groups", groups_text=text)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda g: g.pop("teacher"), "gates 要剛好寫"),
        (lambda g: g.pop("none"), "gates 要剛好寫"),
        (lambda g: g.update(extra="main"), "gates 要剛好寫"),
        (lambda g: g.update(teacher="tables"), "teacher 是 tables"),
        (lambda g: g.update(teacher="C"), "不同的組"),
    ],
)
def test_stops_on_wrong_gates(fake, change, match):
    change(fake.gates)
    fake.stops(match)


def test_main_is_reported_but_does_not_change_the_verdict(fake):
    good = fake.judge()
    second = Fake(fake.dir / "again")
    for s in SEEDS:  # main 改壞：攻擊的分數變最低，攻擊開始前也一直亂報
        z = second.runs[f"new/main-M-s{s}"]
        for c in ("fill", "head"):
            z[f"test|{c}"][second.label > 0] -= 20
            for name, n in CLEAN_COUNTS.items():
                z[f"rec|{name}|{c}"][: n // 2] += 9
    bad = second.judge()
    assert bad["verdict"] == good["verdict"]
    assert bad["report_only"]["main"] != good["report_only"]["main"]
    assert bad["report_only"]["main"]["gates"]["gate1"]["auroc10"]["mean"] < -0.5

    rows, x = good["metrics"]["q_align"], good["report_only"]["main"]
    for gate, key, other, name, k in (
        ("gate1", "auroc10", "C", "auroc10", 1),
        ("gate2", "tpr10_at_fpr1", "S1", "tpr10_at_fpr1", 1),
        ("gate4", "fpr_pp", "C", "fpr_own", 100),
    ):
        want = [k * (rows["main"][str(s)][name] - rows[other][str(s)][name]) for s in SEEDS]
        assert x["gates"][gate][key]["diffs"] == pytest.approx(want, abs=1e-10)
    alarms = [sum(rows["main"][str(s)]["false_alarms_own_by_file"].values()) for s in SEEDS]
    assert x["gates"]["gate3"]["a"]["total"]["sum"] == sum(alarms)
    want = [rows["main"][str(s)]["auroc10"] - rows["S1+score"][str(s)]["auroc10"] for s in SEEDS]
    assert x["minus_teacher"]["q_align"]["auroc10"]["diffs"] == pytest.approx(want, abs=1e-12)
    assert "verdict" not in json.dumps(x) and '"ok"' not in json.dumps(x)
    page = (fake.out / "README.md").read_text(encoding="utf-8")
    section = page.split("## `main`：只報，不影響判定")[1].split("\n## ")[0]
    assert "過 |" not in section and "`main` 減 `S1+score`" in section
