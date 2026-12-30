"""學生模型新考卷的「四關」：只用 numpy 的純函式，規則在看到任何分數以前就寫死。

- 分數：fill、head 用校準窗 A 半對齊後取最大值（``q_align``，判定用；``percentile`` 並列）。
  算法跟 ``fm_train.fuse(how="max")`` 一樣；那個模組會匯入 torch，所以這裡另外寫一份，測試會比對。
- 正常窗：5 個測試組偽裝檔裡、攻擊開始前的 1,321 窗（``CLEAN_COUNTS``）。
- 攻擊窗：原本考卷的 10 類、2,004 窗（12 類扣掉 max_engine_coolant_temp 的注入和偽裝）。
- 原本門檻：校準窗 B 半的第 99 百分位（``np.quantile`` 預設的線性內插，跟原本的 q99 一樣）。
- 誤報 1% 的門檻：這個模型自己在 1,321 窗裡第 14 高的分數，所以誤報最多 13 窗。
- 超過門檻才算警報（``>``，跟 ``student_fm_test.class_metrics`` 一樣）。
- 區間：5 個配對差的平均 ± 2.776 × 標準差（除以 n−1）÷ √5。

標準的原文是 2.2-28 第 2、3 節。四關判完以後該做什麼，在 ``decide``。

輸入不對（NaN、數量不對、少類別）一律丟 ``GateError``，不會給數字。
"""

import math

import numpy as np

SEEDS = (0, 1, 2, 3, 4)
T975 = 2.776  # 規則寫的就是 2.776，不要換成更多位數
SCALES = ("q_align", "percentile")  # 第一個用來判定，第二個只並列

# 跟 canfl.teacher.road.ATTACKS 相同（測試會比對）
ATTACKS = {
    1: "correlated_signal",
    2: "max_engine_coolant_temp",
    3: "max_speedometer",
    4: "reverse_light_off",
    5: "reverse_light_on",
    6: "fuzzing",
    7: "accelerator",
    8: "masq_correlated_signal",
    9: "masq_max_engine_coolant_temp",
    10: "masq_max_speedometer",
    11: "masq_reverse_light_off",
    12: "masq_reverse_light_on",
}
CLASSES10 = {k: n for k, n in ATTACKS.items() if "max_engine_coolant_temp" not in n}

CLEAN_COUNTS = {
    "correlated_signal_attack_3_masquerade": 61,
    "max_engine_coolant_temp_attack_masquerade": 354,
    "max_speedometer_attack_2_masquerade": 280,
    "reverse_light_off_attack_1_masquerade": 291,
    "reverse_light_on_attack_1_masquerade": 335,
}
CLEAN_TOTAL = 1321

ATTACK_TOTAL = 2004  # 10 類合計
FPR1_RANK = 14  # 誤報 1% 的門檻＝正常窗裡第 14 高的分數

GATE1_MARGIN = -0.01  # AUROC
GATE3_TOTAL = 165  # 五次加起來的誤報窗數
GATE3_FILES = dict(zip(CLEAN_COUNTS, (15, 129, 75, 97, 144), strict=True))
GATE4_MEAN = 2.0  # 百分點

# 只吸收浮點誤差，讓「剛好在界線上」照數學上的相等處理（例如 0.95 − 0.96 不會剛好等於 −0.01）。
# 誤報率一格是 1/1321、AUROC 一格約 1e-6，都比這個大很多，不會改變規則。
TOL = 1e-12

PASS, UNCLEAR, FAIL = "過", "分不出來", "沒過"
GATES = ("gate1", "gate2", "gate3", "gate4")
# 下一步要看的五項：第三關的甲、乙分開判
PARTS = ("gate1", "gate2", "gate3a", "gate3b", "gate4")


class GateError(ValueError):
    """輸入或計算不對：停下來，不給數字。"""


def finite(x, what):
    """一維、非空、沒有 NaN 或無限大，不然就停。"""
    x = np.asarray(x)
    if x.ndim != 1 or len(x) == 0:
        raise GateError(f"{what}：要是一維、非空的陣列，收到形狀 {x.shape}")
    if x.dtype.kind not in "fiu":
        raise GateError(f"{what}：要是數字，收到 {x.dtype}")
    bad = int((~np.isfinite(x)).sum())
    if bad:
        raise GateError(f"{what}：有 {bad} 個 NaN 或無限大")
    return x


# ---- 合併（同 fm_train） ----


def percentiles(reference, values):
    ref = np.sort(np.asarray(reference))
    return np.searchsorted(ref, np.asarray(values), side="right") / len(ref)


def quantile_align(reference, values, low=0.5, high=0.99):
    ref = np.asarray(reference, dtype=np.float64)
    q_lo, q_hi = float(np.quantile(ref, low)), float(np.quantile(ref, high))
    span = q_hi - q_lo
    if span <= 0:
        raise GateError("校準窗 A 半的第 50 和第 99 百分位一樣，沒辦法對齊")
    return (np.asarray(values, dtype=np.float64) - q_lo) / span


def fuse(cal_a, scores, scale="q_align"):
    """每個分數各自用校準窗 A 半對齊，再取最大值。只有 fill 或只有 head 時就用那一個。"""
    if set(cal_a) != set(scores) or not scores or not set(scores) <= {"fill", "head"}:
        raise GateError(f"分數種類對不上：校準 {sorted(cal_a)}，要合併的 {sorted(scores)}")
    fn = {"q_align": quantile_align, "percentile": percentiles}[scale]
    parts = [fn(cal_a[k], scores[k]) for k in ("fill", "head") if k in scores]
    return np.stack(parts).max(axis=0)


# ---- 指標 ----


def auroc(normal, attack):
    """隨機一個攻擊窗比隨機一個正常窗高的機率，同分算一半。"""
    normal, attack = np.sort(finite(normal, "正常窗")), finite(attack, "攻擊窗")
    below = np.searchsorted(normal, attack, side="left")
    upto = np.searchsorted(normal, attack, side="right")
    return float((below.sum() + upto.sum()) / 2 / (len(normal) * len(attack)))


def auroc_by_rank(normal, attack):
    """同一個 AUROC 的另一種寫法：平均名次（Mann–Whitney）。只用來核對 ``auroc``。"""
    normal, attack = finite(normal, "正常窗"), finite(attack, "攻擊窗")
    both = np.concatenate([normal, attack])
    _, inverse, counts = np.unique(both, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n, m = len(normal), len(attack)
    return float((rank[n:].sum() - m * (m + 1) / 2) / (n * m))


def q99(scores):
    return float(np.quantile(finite(scores, "定門檻的窗"), 0.99))


def fpr1_threshold(normal):
    """第 14 高的分數。嚴格大於才算警報，所以有同分時誤報只會更少，不會超過 13 窗。"""
    normal = np.sort(finite(normal, "正常窗"))
    if len(normal) < FPR1_RANK:
        raise GateError(f"正常窗只有 {len(normal)} 個，找不到第 {FPR1_RANK} 高的分數")
    return float(normal[-FPR1_RANK])


def alarm_rate(scores, threshold):
    """超過門檻（嚴格大於）的比例。正常窗上是誤報率，攻擊窗上是偵測率。"""
    return float((finite(scores, "要算比例的窗") > threshold).mean())


def model_metrics(cal_a, cal_b, test, test_label, clean, scale="q_align"):
    """一個模型的所有數字。

    ``cal_a``、``cal_b``、``test``：{"fill"／"head": 逐窗分數}；``test_label``：原本考卷的標籤；
    ``clean``：{錄製名: {"fill"／"head": 攻擊開始前那些窗的分數}}，一定要是 5 個檔、窗數相符。
    """
    if set(clean) != set(CLEAN_COUNTS):
        raise GateError(f"正常窗的檔不對：{sorted(clean)}")
    for name, want in CLEAN_COUNTS.items():
        for comp, x in clean[name].items():
            if len(x) != want:
                raise GateError(f"{name}|{comp}：正常窗要 {want} 個，收到 {len(x)} 個")
    groups = [("cal_a", cal_a), ("cal_b", cal_b), ("test", test), *clean.items()]
    for where, scores in groups:
        for comp, x in scores.items():
            finite(x, f"{where}|{comp}")
    test_label = np.asarray(test_label)
    fused_test = fuse(cal_a, test, scale)
    if test_label.shape != fused_test.shape:
        raise GateError(f"test：標籤 {test_label.shape} 和分數 {fused_test.shape} 數量不同")
    by_file = {name: fuse(cal_a, clean[name], scale) for name in CLEAN_COUNTS}
    normal = np.concatenate(list(by_file.values()))
    if len(normal) != CLEAN_TOTAL:
        raise GateError(f"正常窗合計要 {CLEAN_TOTAL} 個，收到 {len(normal)} 個")
    own = q99(fuse(cal_a, cal_b, scale))  # 原本門檻
    at1 = fpr1_threshold(normal)
    per_class = {}
    for label, name in CLASSES10.items():
        attack = fused_test[test_label == label]
        if len(attack) == 0:
            raise GateError(f"原本考卷沒有 {name} 的攻擊窗")
        auc = auroc(normal, attack)
        if abs(auc - auroc_by_rank(normal, attack)) > 1e-9:
            raise GateError(f"{name}：兩種 AUROC 寫法算出來不一樣")
        per_class[name] = {
            "n": len(attack),
            "auroc": auc,
            "tpr_at_fpr1": alarm_rate(attack, at1),
            "tpr_own": alarm_rate(attack, own),
        }
    pooled = fused_test[np.isin(test_label, list(CLASSES10))]
    if len(pooled) != ATTACK_TOTAL:
        raise GateError(f"10 類的攻擊窗合計要 {ATTACK_TOTAL} 個，收到 {len(pooled)} 個")

    def mean10(key):
        return float(np.mean([v[key] for v in per_class.values()]))

    return {
        "auroc10": mean10("auroc"),
        "auroc_pooled": auroc(normal, pooled),
        "tpr10_at_fpr1": mean10("tpr_at_fpr1"),
        "tpr_pooled_at_fpr1": alarm_rate(pooled, at1),
        "tpr10_own": mean10("tpr_own"),
        "tpr_pooled_own": alarm_rate(pooled, own),
        "threshold_fpr1": at1,
        "actual_fpr_at_fpr1": alarm_rate(normal, at1),
        "threshold_own": own,
        "fpr_own": alarm_rate(normal, own),
        "false_alarms_own_by_file": {name: int((x > own).sum()) for name, x in by_file.items()},
        "fpr_own_by_file": {name: alarm_rate(x, own) for name, x in by_file.items()},
        "per_class": per_class,
    }


# ---- 區間和四關 ----


def interval(diffs):
    """5 個配對差的平均和區間。"""
    d = finite(diffs, "配對差").astype(np.float64)
    if len(d) != len(SEEDS):
        raise GateError(f"配對差要 {len(SEEDS)} 個，收到 {len(d)} 個")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = T975 * sd / math.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": mean, "sd": sd, "low": mean - half, "high": mean + half}


def gate1(auroc_diffs):
    """老師模型教 減 真實標籤教，10 類 AUROC。"""
    ci = interval(auroc_diffs)
    if ci["low"] >= GATE1_MARGIN - TOL:
        verdict = PASS
    elif ci["mean"] < GATE1_MARGIN - TOL:
        verdict = FAIL
    else:
        verdict = UNCLEAR
    return {"verdict": verdict, "auroc10": ci}


def gate2(auroc_diffs, tpr_diffs):
    """老師模型教 減 只練填空，10 類 AUROC 和誤報 1% 時的偵測率。"""
    a, t = interval(auroc_diffs), interval(tpr_diffs)
    if a["low"] > TOL and t["low"] > TOL:
        verdict = PASS
    elif a["mean"] <= TOL or t["mean"] <= TOL:
        verdict = FAIL
    else:
        verdict = UNCLEAR
    return {"verdict": verdict, "auroc10": a, "tpr10_at_fpr1": t}


def gate3(false_alarms, tpr_diffs):
    """第三關。甲：老師模型教的，用原本門檻，五次加起來的誤報窗數。
    乙：老師模型教 減 只練填空，原本門檻的偵測率。

    ``false_alarms``：{檔: 五次各自的誤報窗數}。用窗數判，不用百分比。
    """
    if set(false_alarms) != set(GATE3_FILES):
        raise GateError(f"第三關的檔不對：{sorted(false_alarms)}")
    files = {}
    for name, limit in GATE3_FILES.items():
        n = finite(false_alarms[name], f"{name} 的誤報窗數")
        if len(n) != len(SEEDS) or n.dtype.kind not in "iu":
            raise GateError(f"{name}：誤報窗數要是 {len(SEEDS)} 個整數，收到 {n.tolist()}")
        if n.min() < 0 or n.max() > CLEAN_COUNTS[name]:
            raise GateError(f"{name}：誤報窗數要在 0～{CLEAN_COUNTS[name]}，收到 {n.tolist()}")
        total = int(n.sum())
        files[name] = {"seeds": n.tolist(), "sum": total, "limit": limit, "ok": total <= limit}
    total = sum(v["sum"] for v in files.values())
    part_a = total <= GATE3_TOTAL and all(v["ok"] for v in files.values())
    ci = interval(tpr_diffs)
    part_b = ci["low"] > TOL
    return {
        "verdict": PASS if part_a and part_b else FAIL,
        "a": {
            "verdict": PASS if part_a else FAIL,
            "total": {"sum": total, "limit": GATE3_TOTAL, "ok": total <= GATE3_TOTAL},
            "files": files,
        },
        "b": {"verdict": PASS if part_b else FAIL, "tpr10_own": ci},
    }


def gate4(fpr_diffs_pp):
    """老師模型教 減 真實標籤教的誤報率（百分點），各用自己的原本門檻。只看平均。"""
    ci = interval(fpr_diffs_pp)
    return {"verdict": PASS if ci["mean"] <= GATE4_MEAN + TOL else FAIL, "fpr_pp": ci}


def paired(a, b, key, factor=1.0):
    """同一個種子相減：``a[種子][key] − b[種子][key]``，照種子 0～4 排。"""
    for side in (a, b):
        if set(side) != set(SEEDS):
            raise GateError(f"種子要剛好是 {list(SEEDS)}，收到 {sorted(side)}")
    return [factor * (a[s][key] - b[s][key]) for s in SEEDS]


def four_gates(teacher, labels, none):
    """四關各自的數字和判定（第三關分甲、乙）。

    三組是老師模型教、真實標籤教、只練填空，各是 {種子: ``model_metrics(..., "q_align")`` 的結果}。
    """
    return {
        "gate1": gate1(paired(teacher, labels, "auroc10")),
        "gate2": gate2(paired(teacher, none, "auroc10"), paired(teacher, none, "tpr10_at_fpr1")),
        "gate3": gate3(
            {f: [teacher[s]["false_alarms_own_by_file"][f] for s in SEEDS] for f in CLEAN_COUNTS},
            paired(teacher, none, "tpr10_own"),
        ),
        "gate4": gate4(paired(teacher, labels, "fpr_own", 100.0)),
    }


def judge(teacher, labels, none, student_changed, teacher_reopened):
    """四關、兩句總結和下一步。三組的意思同 ``four_gates``。"""
    result = four_gates(teacher, labels, none)
    parts = {k: result[k]["verdict"] for k in ("gate1", "gate2", "gate4")}
    parts |= {f"gate3{k}": result["gate3"][k]["verdict"] for k in ("a", "b")}
    return {**result, **decide(parts, student_changed, teacher_reopened)}


NEXT_STEPS = {
    "reopen_teacher": "重開老師模型",
    "drop_teacher": "拿掉老師模型，照實寫",
    "revise_once": "把問題合起來，學生模型的做法只改一次，四關全部重考，以那一次為準",
    "ask_professor": "只剩第三關甲沒過（攻擊開始前還在亂報）：要不要開始聯邦學習，請教授決定例外",
    "keep_provisional": "寫成限制，維持暫定版；想開始聯邦學習，要教授同意例外",
    "finalize": "定案，也可以說「夠用」",
}
FINALIZE_YES, FINALIZE_IF_AGREED, FINALIZE_NO = "可以", "教授同意例外才可以", "不可以"
EXCEPTION_UNCLEAR = "第一關或第二關分不出來，想用暫定版開始聯邦學習"
EXCEPTION_GATE3A = "第三關甲重考還是沒過，想開始聯邦學習"


def decide(parts, student_changed, teacher_reopened):
    """五項判定 → 下一步、可不可以定案、可不可以說夠用（2.2-28 第 2 節的五個步驟，照順序）。

    ``student_changed``：學生模型的做法已經改過一次；``teacher_reopened``：老師模型已經重開過。
    ``exceptions``：想直接開始聯邦學習時，要教授同意的例外（可能兩種都要）。
    ``if_refused``：教授不同意例外的時候怎麼辦；沒有例外可以申請就是 None。
    """
    if not isinstance(student_changed, bool) or not isinstance(teacher_reopened, bool):
        raise GateError("student_changed、teacher_reopened 要是 True 或 False")
    if set(parts) != set(PARTS):
        raise GateError(f"要剛好五項判定 {PARTS}，收到 {sorted(parts)}")
    for k in PARTS:
        allowed = (PASS, UNCLEAR, FAIL) if k in ("gate1", "gate2") else (PASS, FAIL)
        if parts[k] not in allowed:
            raise GateError(f"{k} 的判定要是 {allowed} 之一，收到 {parts[k]!r}")
    failed = {k for k in PARTS if parts[k] == FAIL}
    exceptions = []
    if UNCLEAR in parts.values():
        exceptions.append(EXCEPTION_UNCLEAR)
    if "gate3a" in failed:
        exceptions.append(EXCEPTION_GATE3A)
    if "gate1" in failed:
        action = "reopen_teacher"
    elif failed and not student_changed:
        action = "revise_once"
    elif failed - {"gate3a"}:
        action = "reopen_teacher"
    elif failed:
        action = "ask_professor"
    elif exceptions:
        action = "keep_provisional"
    else:
        action = "finalize"
    if action == "reopen_teacher" and teacher_reopened:
        action = "drop_teacher"
    if action not in ("ask_professor", "keep_provisional"):
        exceptions = []  # 還要改、要重開、要拿掉，或已經全過：都沒有例外可以申請
    if_refused = None
    if exceptions and teacher_reopened:
        if_refused = "教授如果不同意，就拿掉老師模型（已經重開過一次，不能再重開）"
    elif exceptions:
        if_refused = "教授如果不同意，就重開老師模型，或拿掉它，由教授選"
    if action == "finalize":
        can_finalize = FINALIZE_YES
    elif action == "ask_professor" and parts["gate1"] == parts["gate2"] == PASS:
        can_finalize = FINALIZE_IF_AGREED
    else:
        can_finalize = FINALIZE_NO
    return {
        "can_finalize": can_finalize,
        "good_enough": action == "finalize",
        "next_step": {
            "action": action,
            "text": NEXT_STEPS[action],
            "exceptions": exceptions,
            "if_refused": if_refused,
        },
    }


# ---- 2.3-22：考前修訂以後的判定（舊的函式一個字都不改，原本的登記照樣算） ----

# 凍結的老師模型自己在每一檔的誤報窗數（2.2-28 第三關甲那張表），只當參考線
TEACHER_ALARMS = dict(zip(CLEAN_COUNTS, (0, 8, 1, 5, 12), strict=True))
REVISED_PARTS = ("gate1", "gate2", "gate3b", "gate4")  # 判的四項；第三關甲只報不判
PART_TITLES = dict(zip(PARTS, ("第一關", "第二關", "第三關甲", "第三關乙", "第四關"), strict=True))
KEEP_RESULT = "這次學生模型的結果照實保留，不換另一版補救"
REVISED_STEPS = {  # 下一步: (結論, 怎麼處理)
    "finalize": ("研究用的訓練方法定案", "選定為後續聯邦學習研究的固定訓練方法"),
    "keep_provisional": (
        "暫定版",
        "維持暫定版，論文寫明證據不足。暫定版不算研究用的訓練方法定案；要用它做聯邦學習，"
        "開始前另外登記研究目的、可以主張的結論和限制，不能因此改判這次期末考的結果",
    ),
    "reopen_teacher": ("沒過", f"照 2.2-28 處理老師模型：重開老師模型；{KEEP_RESULT}"),
    "drop_teacher": (
        "沒過",
        f"照 2.2-28 處理老師模型：已經重開過一次，所以拿掉老師模型，照實寫；{KEEP_RESULT}",
    ),
}
PAPER_WORDS = (
    "在 ROAD 和本研究涵蓋的攻擊類型下，學生模型通過考前修訂的四項相對性能標準，"
    "選定為後續聯邦學習研究的固定訓練方法；攻擊開始前的絕對誤報另外報告，"
    "本研究沒有據此確認實際應用的適用性。"
)
WITHIN_LIMIT = "也符合原本第三關甲的上限"


def decide_revised(parts, student_changed, teacher_reopened):
    """四項判定 → 2.3-22 第三節那張表的三種結論。失敗優先；沒有例外可以申請。

    ``parts`` 要剛好是 ``REVISED_PARTS``：把第三關甲放進來就停。``student_changed`` 一定要是
    True：換成每條訊息各教一個分數，已經用掉 2.2-28 的「學生模型只能改一次」。
    """
    if student_changed is not True:
        raise GateError("照 2.3-22，學生模型的做法已經算改過一次：student_changed 要是 True")
    if not isinstance(teacher_reopened, bool):
        raise GateError("teacher_reopened 要是 True 或 False")
    if set(parts) != set(REVISED_PARTS):
        raise GateError(f"修訂後只判 {REVISED_PARTS}，收到 {sorted(parts)}")
    for k in REVISED_PARTS:
        allowed = (PASS, UNCLEAR, FAIL) if k in ("gate1", "gate2") else (PASS, FAIL)
        if parts[k] not in allowed:
            raise GateError(f"{k} 的判定要是 {allowed} 之一，收到 {parts[k]!r}")
    failed = [k for k in REVISED_PARTS if parts[k] == FAIL]
    unclear = [k for k in REVISED_PARTS if parts[k] == UNCLEAR]
    if failed:
        action = "drop_teacher" if teacher_reopened else "reopen_teacher"
    else:
        action = "keep_provisional" if unclear else "finalize"
    conclusion, text = REVISED_STEPS[action]
    return {
        "conclusion": conclusion,
        "action": action,
        "text": text,
        "all_four_passed": action == "finalize",
        "failed": failed,
        "unclear": unclear,
    }


def judge_revised(teacher, labels, none, student_changed, teacher_reopened):
    """2.3-22 的判定，和照原本登記（2.2-28）的判定並列。三組的意思同 ``four_gates``。

    第三關甲照原本的 ``gate3`` 算，結果不交給 ``decide_revised``。
    """
    found = four_gates(teacher, labels, none)
    parts = {k: found[k]["verdict"] for k in ("gate1", "gate2", "gate4")}
    parts |= {f"gate3{k}": found["gate3"][k]["verdict"] for k in ("a", "b")}
    four = {k: parts[k] for k in REVISED_PARTS}
    revised = decide_revised(four, student_changed, teacher_reopened)
    old = decide(parts, student_changed, teacher_reopened)
    within = parts["gate3a"] == PASS
    words = None
    if revised["all_four_passed"]:
        words = PAPER_WORDS + (f"{WITHIN_LIMIT}。" if within else "")
    return {
        "gates": found,
        "original": {
            "rules": "2.2-28",
            "parts": {k: parts[k] for k in PARTS},
            "all_four_passed": old["good_enough"],
            "failed": [k for k in PARTS if parts[k] == FAIL],
            "unclear": [k for k in PARTS if parts[k] == UNCLEAR],
            # 舊的 ``decide`` 會走到哪一步。只供並列：例外條款已經被 2.3-22 取消，不能照它做
            "action_for_reference_only": old["next_step"]["action"],
        },
        "revised": {
            "rules": "2.3-22",
            "parts": four,
            **revised,
            "paper_words": words,
        },
        "gate3a_report_only": {
            "false_alarms": found["gate3"]["a"]["total"]["sum"],
            "rate": found["gate3"]["a"]["total"]["sum"] / (CLEAN_TOTAL * len(SEEDS)),
            "within_original_limit": within,
            "teacher_model_rate": sum(TEACHER_ALARMS.values()) / CLEAN_TOTAL,
        },
    }


COMPARISON_HEAD = ("項目", "實測", "照原本的登記（2.2-28）", "修訂後的用途")


def comparison_rows(judged):
    """2.3-22 第三節固定格式的並列表，六列。判定只抄 ``judge_revised`` 的結果。"""

    def show(ci, digits, factor=1):
        mean, low, high = (factor * ci[k] for k in ("mean", "low", "high"))
        return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"

    g, was, now = judged["gates"], judged["original"], judged["revised"]
    a, b = g["gate3"]["a"], g["gate3"]["b"]
    high = {n: f for n, f in a["files"].items() if not f["ok"]}
    over = [f"`{n}` {f['sum']} 窗（上限 {f['limit']}）" for n, f in high.items()]
    measured = {
        "gate1": f"10 類 AUROC 差 {show(g['gate1']['auroc10'], 5)}",
        "gate2": f"10 類 AUROC 差 {show(g['gate2']['auroc10'], 5)}；"
        f"誤報 1% 時的偵測率差 {show(g['gate2']['tpr10_at_fpr1'], 3, 100)} 個百分點",
        "gate3a": f"五次共 {a['total']['sum']} 窗，"
        f"{100 * judged['gate3a_report_only']['rate']:.2f}%；"
        f"超過每檔上限的：{'、'.join(over) or '沒有'}",
        "gate3b": f"原本門檻的偵測率差 {show(b['tpr10_own'], 3, 100)} 個百分點",
        "gate4": f"原本門檻的誤報率差 {show(g['gate4']['fpr_pp'], 3)} 個百分點，只看平均",
    }
    limit = f"（合計上限 {GATE3_TOTAL} 窗，另有每檔上限）"
    rows = [
        [
            PART_TITLES[k],
            measured[k],
            was["parts"][k] + (limit if k == "gate3a" else ""),
            "主判" if k in REVISED_PARTS else "只報",
        ]
        for k in PARTS
    ]
    said = {True: "全過", False: "沒有全過"}
    whole = [f"原本的四關：{said[was['all_four_passed']]}"]
    whole += [f"修訂後的四項：{said[now['all_four_passed']]}"]
    return [*rows, ["整體", "見上面五列", *whole]]
