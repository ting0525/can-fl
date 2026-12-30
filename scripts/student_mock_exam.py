"""模擬考版的四關（2.3-19）：挑學生模型的教法用。不讀、不算任何一個考卷的窗。

    PYTHONPATH=src:scripts python scripts/student_mock_exam.py jobs [--smoke]      # 7 次訓練
    PYTHONPATH=src:scripts python scripts/student_mock_exam.py inputs --name <模型>  # 訓練前記檔
    PYTHONPATH=src:scripts python scripts/student_mock_exam.py score --out <分數>    # 要顯示卡
    PYTHONPATH=src:scripts python scripts/student_mock_exam.py score --unseen --out <分數二>
    PYTHONPATH=src:scripts python scripts/student_mock_exam.py score --last --out <分數三>
    PYTHONPATH=src:scripts python scripts/student_mock_exam.py judge --scores <分數> \\
        --unseen <分數二> --last <分數三> --out <結果>

規則寫在 docs/steps/2.3-19-student-score-per-message.md，跟 2.2-28 的四關一樣，只換窗：

- 正常窗換成模擬考組 4 個偽裝檔裡、攻擊開始前的 1,508 窗；攻擊窗換成模擬考的 760 窗。
- 第三關甲的合計上限一樣是 2.5%；每一檔是老師模型自己在那一檔的誤報，加 5 個百分點。
- 每次拿掉一個檔再判一次，全部都過才算過，免得只靠其中一個檔。

``--unseen`` 是藏起一類的舊模型，``--last`` 是改用最後一步的存檔（不靠標籤挑），
「分數打亂」是對照。這三樣都只列數字，不影響挑選。

``score`` 的輸出格式跟 ``student_retest_eval.py`` 一樣，中斷可以接著跑，已經有的分數不覆蓋。
``judge`` 只用 numpy。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import student_gates as sg
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli

from canfl.student import gates as G

RUNS = rr_jobs.RUNS
NEW_ROOT = "student-dense-20261229"
RETEST = "student-retest-20261228/runs"
C1B = "student-fm-guided-20261129/C1b"
SEEN = "student-rerun-20261219/seen"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-dense-smoke-20261229"
PACK = rr_jobs.STUDY / "K/all"
SEEDS = G.SEEDS

NAMES = {
    "S1+score": "只教分數，每窗一個",
    "main": "分數加特徵，每窗一個",
    "S1+dense": "只教分數，每條訊息各一個",
    "main-dense": "分數加特徵，每條訊息各一個",
    "C": "真實標籤教",
    "S1": "只練填空",
    "S1+dense-shuffled": "對照：只教分數、每條訊息各一個，但分數打亂",
}
LABELS, NONE = "C", "S1"
CANDIDATES = ("S1+score", "main", "S1+dense", "main-dense")
ORDER = ("S1+dense", "main-dense")  # 都過的話選前面的：不教特徵，比較簡單
SHUFFLED = "S1+dense-shuffled"  # 老師模型的分數換到別的窗上（2.3-11 的對照，種子 2313）
SHUFFLE_SEED = 2313
TRAINED_AS = {SHUFFLED: "S1+dense"}  # 訓練程式裡的組別
GROUP_SEEDS = {SHUFFLED: (0, 1, 2)}  # 其他都是 5 次
NEW = {"S1+dense": (0, 1, 2, 3, 4), "main-dense": (3, 4), SHUFFLED: (0, 1, 2)}
PACK_FILES = {
    "S1+dense": ("manifest.json", "windows.npz", "fm_msg_nll.npz"),
    "main-dense": ("manifest.json", "windows.npz", "fm_msg_nll.npz", "fm_feat_msg32.npz"),
}

# 模擬考組的偽裝檔：攻擊開始前的正常窗數，和老師模型（凍結的那一份）自己在上面的誤報窗數
CLEAN = {
    "correlated_signal_attack_1_masquerade": 153,
    "max_speedometer_attack_1_masquerade": 766,
    "reverse_light_off_attack_2_masquerade": 227,
    "reverse_light_on_attack_2_masquerade": 362,
}
TEACHER_ALARMS = dict(zip(CLEAN, (3, 8, 2, 47), strict=True))
CLEAN_TOTAL = 1508
ATTACK_TOTAL = 760
FILE_LIMITS = dict(zip(CLEAN, (53, 229, 66, 325), strict=True))  # 五次加起來最多幾窗
TOTAL_PERCENT = 2.5  # 合計的上限，跟 2.2-28 一樣
ALL = tuple(CLEAN)
FILE_SETS = {"全部": ALL} | {f"拿掉 {n}": tuple(x for x in ALL if x != n) for n in ALL}
UNSEEN = {"S1+score": SEEDS, "main": SEEDS, "main-dense": (0, 1, 2), "C": (0, 1, 2)}


class MockError(SystemExit):
    """輸入不對：停下來，不給數字。"""


# ---- 訓練清單 ----


def rank_at_1_percent(n):
    """誤報 1% 的門檻是第幾高的分數：``n`` 窗裡最多讓 1% 超過（1,508 窗是第 16 高）。"""
    return n // 100 + 1


def total_limit(n):
    """五次加起來，合計最多幾窗。"""
    return int(n * len(SEEDS) * TOTAL_PERCENT / 100 + 1e-9)


def run_path(group, seed, family=None):
    """模型的資料夾，相對於 ``student-road/runs``。``family``：藏起來的類別（舊模型）。"""
    if family and group == "main-dense":
        return f"student-rerun-20261219/loo/s-{family}-dense-s{seed}"
    if family:
        return f"student-fm-guided-20261129/C2-loo/{family}-{group}-M-s{seed}"
    if seed in NEW.get(group, ()):
        return f"{NEW_ROOT}/runs/{group}-M-s{seed}"
    if group == "main-dense":
        return f"{SEEN}/s-dense-s{seed}"
    return f"{C1B if seed < 3 else RETEST}/{group}-M-s{seed}"


def all_runs(unseen=False):
    """{(組別, 種子, 藏起來的類別): 資料夾}。"""
    if unseen:
        return {
            (g, s, f): run_path(g, s, f)
            for g, seeds in UNSEEN.items()
            for s in seeds
            for f in rr_jobs.FAMILIES
        }
    return {(g, s, None): run_path(g, s) for g in NAMES for s in GROUP_SEEDS.get(g, SEEDS)}


def new_names():
    return {f"{g}-M-s{s}": (g, s) for s in SEEDS for g in NEW if s in NEW[g]}


def train_line(name, group, seed, trial=False):
    root = TRIAL if trial else RUNS / NEW_ROOT
    record = f"{rr_jobs.env()} scripts/student_mock_exam.py inputs --name {name} --to {root}/inputs"
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_train",
        f"--group {TRAINED_AS.get(group, group)} --size M --seed {seed} --schedule T",
        f"--shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--pack {PACK} --out {root}/runs/{name}",
    ]
    if group == "main-dense":
        parts.append("--feat msg32")
    if group == SHUFFLED:
        parts.append(f"--shuffle-targets {SHUFFLE_SEED}")
    parts.append("--select-scale percentile")
    if trial:
        parts.append("--smoke")
    return rr_jobs.line(name, f"{record} && {' '.join(parts)}")


def jobs(args):
    names = new_names()
    if args.smoke:
        keep = ("S1+dense-M-s0", "main-dense-M-s3", f"{SHUFFLED}-M-s0")
        names = {n: v for n, v in names.items() if n in keep}
    print("\n".join(train_line(n, g, s, args.smoke) for n, (g, s) in names.items()))


def describe_inputs(name, base=RUNS, digest=retest.sha):
    """這一次訓練會讀的檔和 sha256。窗要跟做兩張表的知識包時記下的一樣。"""
    group, _ = new_names()[name]
    shared = base / rr_jobs.SHARED.relative_to(RUNS)
    pack = base / PACK.relative_to(RUNS)
    paths = {"calibration": base / rr_jobs.CALIBRATION.relative_to(RUNS)}
    paths |= {f"shared/{f}": shared / f for f in tables_cli.SHARED_FILES}
    paths |= {f"pack/{f}": pack / f for f in PACK_FILES[TRAINED_AS.get(group, group)]}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    known = base / tables_cli.PACKS.relative_to(RUNS) / "all/manifest.json"
    want = retest.read_json(known)["source_pack_sha256"]
    for f in ("windows.npz", "manifest.json"):
        if files[f"pack/{f}"]["sha256"] != want[f]:
            raise MockError(f"停止：知識包的 {f} 跟 12/29 做兩張表的時候不一樣")
    return {"name": name, "group": group, "files": files}


def inputs(args):
    if args.name not in new_names():
        raise MockError(f"停止：{args.name} 不是登記的 {len(new_names())} 個模型")
    found = describe_inputs(args.name)
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if retest.read_json(path) != found:
            raise MockError(f"停止：{path} 記下的檔跟現在的不一樣")
        print(f"{args.name}：輸入檔沒有變", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{args.name}：記下 {path}", flush=True)


# ---- 打分 ----


def check_model(base, run, group, seed, locked, digest=retest.sha, family=None, last=False):
    """一個模型 → (第幾步, 三個檔的 sha256, 問題)。不印也不回傳成績。

    ``last``：不用挑出來的存檔，改用最後一步的。
    """
    path = base / run
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, None, [f"沒有 {'、'.join(absent)}"]
    config, metrics = (
        retest.read_json(path / "config.json"),
        retest.read_json(path / "metrics.json"),
    )
    want = {"group": TRAINED_AS.get(group, group), "size": "M", "seed": seed}
    want |= {"held_family": family, "smoke": False}
    bad = [f"{k}：{config.get(k)}，應該是 {v}" for k, v in want.items() if config.get(k) != v]
    if len(str(config.get("commit"))) != 40:
        bad.append("沒有記錄程式的提交編號")
    # 藏起一類的「每條訊息各一個」當初在 2080 Ti 上練；它們只列數字，不拿來挑
    old_card = family and group == "main-dense"
    if ("RTX 2080 Ti" if old_card else retest.GPU) not in str(config.get("gpu")):
        bad.append(f"顯示卡是 {config.get('gpu')}")
    if config.get("select_scale", retest.SELECT_SCALE) != retest.SELECT_SCALE:
        bad.append(f"挑存檔用的是 {config['select_scale']}")
    shuffle = SHUFFLE_SEED if group == SHUFFLED else None
    if config.get("shuffle_targets_seed") != shuffle:
        bad.append(f"打亂分數的種子是 {config.get('shuffle_targets_seed')}，應該是 {shuffle}")
    dev = metrics["development"]
    step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
    if step != metrics["selected_step"] or not (path / f"step-{step}.pt").is_file():
        return None, None, [*bad, "選到的存檔不對，或檔案不見了"]
    chosen = step
    if last:
        step = int(config["steps"])
        if not (path / f"step-{step}.pt").is_file():
            return None, None, [*bad, "最後一步的存檔不見了"]
    files = {
        "config_sha256": path / "config.json",
        "metrics_sha256": path / "metrics.json",
        "checkpoint_sha256": path / f"step-{step}.pt",
    }
    hashes = {k: digest(p) for k, p in files.items()}
    if run in locked:
        same = [k for k in hashes if k != "checkpoint_sha256" or step == chosen]
        bad += [f"{k} 跟 12/19 鎖定檔不一樣" for k in same if hashes[k] != locked[run][k]]
    elif run.startswith(NEW_ROOT):
        record = base / NEW_ROOT / "inputs" / f"{path.name}.json"
        if not record.is_file():
            bad.append("沒有訓練前記下的檔")
        elif retest.read_json(record) != describe_inputs(path.name, base, digest):
            bad.append("訓練前記下的檔跟現在的不一樣")
    return step, hashes, bad


def plan_models(base, locked, unseen=False, smoke=False, last=False):
    out, wrong = {}, []
    for (group, seed, family), run in all_runs(unseen).items():
        if smoke and not (base / run / "metrics.json").is_file():
            continue
        step, hashes, bad = check_model(base, run, group, seed, locked, family=family, last=last)
        if bad:
            wrong.append(f"{run}：{'；'.join(bad)}")
        else:
            out[run] = {"group": group, "seed": seed, "held_family": family, "step": step}
            out[run] |= hashes
    if wrong:
        raise MockError("停止：\n" + "\n".join(wrong))
    return dict(list(out.items())[:1]) if smoke else out


def clean_index(context, meta):
    """模擬考組每個偽裝檔裡，攻擊開始前的窗。數量對不上就停。"""
    found = {}
    for s in context.segments:
        name = s.name.split("#")[0]
        if name in CLEAN:
            start = float(meta[name]["injection_interval"][0])
            index, total = sg.clean_windows(s.frames.ts, s.frames.injected, start)
            found[name] = (np.asarray(index, dtype=np.int64), int(total))
    counts = {n: len(v[0]) for n, v in found.items()}
    if counts != CLEAN:
        raise MockError(f"停止：攻擊開始前的窗數不對，{counts}")
    return found


def keep_only_mock(windows, sets, found):
    """把窗和要打分的東西縮到只剩校準、模擬考、模擬考組的 4 個偽裝檔。"""
    windows = {k: v for k, v in windows.items() if not k.startswith("test_")}
    windows |= {f"clean|{n}|index": index for n, (index, _) in found.items()}
    windows |= {f"clean|{n}|total": np.array(total) for n, (_, total) in found.items()}
    names = {"cal_a", "cal_b", "dev", *(f"rec|{n}" for n in found)}
    missing = names - set(sets)
    if missing:
        raise MockError(f"停止：少了 {sorted(missing)}")
    return windows, {k: v for k, v in sets.items() if k in names}


def score(args):
    lock_path = RUNS / retest.OLD_LOCK
    lock = retest.read_json(lock_path)
    locked = {r["run"]: r for r in lock["runs"]}
    if args.unseen and args.last:
        raise MockError("停止：--unseen 和 --last 一次只能用一個")
    models = plan_models(RUNS, locked, args.unseen, args.smoke, args.last)

    import student_rerun_eval as rr  # 會匯入 torch

    rr.verify({**lock, "runs": []})
    windows, sets, vocab = retest.load_inputs(rr, rr_jobs.CALIBRATION, lock, smoke=True)
    meta = retest.read_json(rr.sft.META)
    found = clean_index(rr.data.RoadWindows.load(), meta)
    windows, sets = keep_only_mock(windows, sets, found)
    device = rr.torch.device("cuda")

    def score_one(name, info):
        model, head, fill = rr.load(RUNS / name, info["step"], vocab, device)
        saved = {}
        for part, x in sets.items():
            values = rr.fm_train.score_windows(model, x, device, head, fill=fill)
            saved |= {f"{part}|{c}": v for c, v in values.items()}
        del model
        rr.torch.cuda.empty_cache()
        return saved

    plan = {
        "smoke": args.smoke,
        "unseen": args.unseen,
        "last": args.last,
        "runs": models,
        "calibration_sha256": lock["calibration_sha256"],
        "old_lock_sha256": retest.sha(lock_path),
        "script_sha256": retest.sha(__file__),
    }
    retest.score_all(args.out, plan, windows, score_one)


# ---- 判定（只用 numpy） ----


def fused_scores(z, clean):
    """一個模型合成以後的分數：校準窗 B 半、模擬考、每一檔攻擊開始前的窗。"""
    comps = [c for c in ("fill", "head") if f"cal_a|{c}" in z]
    cal_a = {c: z[f"cal_a|{c}"] for c in comps}

    def fused(part):
        return G.finite(G.fuse(cal_a, {c: z[f"{part}|{c}"] for c in comps}), part)

    files = {n: fused(f"rec|{n}")[clean[n]] for n in CLEAN}
    if {n: len(x) for n, x in files.items()} != CLEAN:
        raise MockError("停止：攻擊開始前的窗數不對")
    return {"cal_b": fused("cal_b"), "dev": fused("dev"), "files": files}


def metrics(scores, labels, files=ALL):
    """一個模型在模擬考上的數字。``files``：正常窗用哪幾個檔。"""
    if (labels > 0).sum() != ATTACK_TOTAL:
        raise MockError("停止：模擬考的攻擊窗數不對")
    own, dev = G.q99(scores["cal_b"]), scores["dev"]
    normal = np.concatenate([scores["files"][n] for n in files])
    at1 = float(np.sort(normal)[-rank_at_1_percent(len(normal))])
    rows = {}
    for label, name in G.CLASSES10.items():
        attack = dev[labels == label]
        rows[name] = {
            "auroc": G.auroc(normal, attack),
            "tpr_at_fpr1": G.alarm_rate(attack, at1),
            "tpr_own": G.alarm_rate(attack, own),
        }
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in rows["fuzzing"]}
    return {
        "auroc10": mean["auroc"],
        "tpr10_at_fpr1": mean["tpr_at_fpr1"],
        "tpr10_own": mean["tpr_own"],
        "fpr_own": G.alarm_rate(normal, own),
        "alarms": {n: int((scores["files"][n] > own).sum()) for n in files},
        "fpr_dev_normal": G.alarm_rate(dev[labels == 0], own),
        "threshold_own": own,
        "per_class": rows,
    }


def gate3a(models, files=ALL):
    """第三關甲：五次加起來的誤報窗數，合計和每一檔都不能超過上限。"""
    sums = {n: sum(models[s]["alarms"][n] for s in SEEDS) for n in files}
    total, limit = sum(sums.values()), total_limit(sum(CLEAN[n] for n in files))
    ok = total <= limit and all(sums[n] <= FILE_LIMITS[n] for n in files)
    return {
        "verdict": G.PASS if ok else G.FAIL,
        "total": total,
        "limit": limit,
        "files": sums,
    }


def five_items(teacher, labels, none, files=ALL):
    """2.2-28 的四關（第三關分甲、乙），窗換成模擬考的。"""
    own = G.interval(G.paired(teacher, none, "tpr10_own"))
    return {
        "gate1": G.gate1(G.paired(teacher, labels, "auroc10")),
        "gate2": G.gate2(
            G.paired(teacher, none, "auroc10"), G.paired(teacher, none, "tpr10_at_fpr1")
        ),
        "gate3a": gate3a(teacher, files),
        "gate3b": {"verdict": G.PASS if own["low"] > G.TOL else G.FAIL, "tpr10_own": own},
        "gate4": G.gate4(G.paired(teacher, labels, "fpr_own", 100.0)),
    }


def choose(items):
    """照登記的順序，選第一個「每一種檔的組合、五項都過」的；都沒有就不換。

    ``items``：{教法: {檔的組合: 五項}}。分不出來不算過。
    """
    for group in ORDER:
        if all(v["verdict"] == G.PASS for five in items[group].values() for v in five.values()):
            return group
    return None


def load_scores(folder, unseen=False, last=False):
    """{(組別, 種子, 藏起來的類別): 合成以後的分數}，和模擬考的標籤。"""
    result = retest.read_json(folder / "result.json")
    saved = retest.read_json(folder / "scores.json")
    want = {run: key for key, run in all_runs(unseen).items()}
    if result["smoke"] or set(result["runs"]) != set(want):
        raise MockError(f"停止：{folder} 不是 {len(want)} 個模型的正式打分")
    if result.get("last", False) != last or result.get("unseen", False) != unseen:
        raise MockError(f"停止：{folder} 不是這一種打分（挑出來的、最後一步的、藏起一類的）")
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        labels = z["dev_label"]
        clean = {n: z[f"clean|{n}|index"] for n in CLEAN}
    out = {}
    for run, key in want.items():
        path = folder / retest.score_file(run)
        if retest.sha(path) != saved[run]:
            raise MockError(f"停止：{path} 跟打分時記下的不一樣")
        with np.load(path, allow_pickle=False) as z:
            out[key] = fused_scores(dict(z), clean)
    return out, labels


def by_group(scores, labels, files=ALL):
    out = {g: {} for g in NAMES}
    for (group, seed, _), x in scores.items():
        out[group][seed] = metrics(x, labels, files)
    return out


def unseen_rows(seen, unseen, labels):
    """沒看過的攻擊：每一類只看藏起它的那個模型，注入和偽裝平均，再把 6 類平均。只列。"""
    rows = {}
    for group in (*UNSEEN, NONE):
        per_seed = []
        for seed in UNSEEN.get(group, SEEDS):
            found = []
            for family in rr_jobs.FAMILIES:
                source = seen[NONE, seed, None] if group == NONE else unseen[group, seed, family]
                m = metrics(source, labels)
                kept = [v for k, v in m["per_class"].items() if k.removeprefix("masq_") == family]
                row = {k: float(np.mean([v[k] for v in kept])) for k in kept[0]}
                found.append(row | {"fpr_own": m["fpr_own"]})
            per_seed.append({k: float(np.mean([f[k] for f in found])) for k in found[0]})
        rows[group] = per_seed
    return rows


def pct(x):
    return f"{100 * x:.1f}%"


def table(head, rows, right=1):
    marks = ["---"] * right + ["---:"] * (len(head) - right)
    lines = [head, marks, *rows]
    return ["| " + " | ".join(map(str, x)) + " |" for x in lines] + [""]


def readme(models, items, chosen, unseen, last=None):
    def avg(rows, key):
        return float(np.mean([r[key] for r in rows]))

    picked = f"換成「{NAMES[chosen]}」（`{chosen}`）" if chosen else "兩種新的都沒有全過，不換"
    out = ["# 模擬考版的四關（2.3-19）", "", f"結果：{picked}。", ""]
    out += ["只用模擬考的窗，沒有碰考卷。規則在 2.3-19 的登記。", ""]
    keys = ("fpr_own", "tpr10_own", "tpr10_at_fpr1")
    rows = []
    for g, name in NAMES.items():
        m = list(models[g].values())
        rows.append(
            [f"{name}（`{g}`）", *(pct(avg(m, k)) for k in keys), f"{avg(m, 'auroc10'):.4f}"]
        )
    head = ["教法（平均）", "攻擊開始前誤報", "偵測率", "誤報 1% 時的偵測率", "AUROC"]
    out += table(head, rows)
    names = ("第一關", "第二關", "第三關甲", "第三關乙", "第四關")
    rows = [
        [NAMES[g], label, *(v["verdict"] for v in five.values())]
        for g in CANDIDATES
        for label, five in items[g].items()
    ]
    out += table(["教法", "用哪些檔", *names], rows, right=7)
    rows = [["上限", *FILE_LIMITS.values(), total_limit(CLEAN_TOTAL)]]
    for g in CANDIDATES:
        a = items[g]["全部"]["gate3a"]
        rows.append([NAMES[g], *a["files"].values(), a["total"]])
    out += ["第三關甲，五次加起來的誤報窗數：", "", *table(["教法", *CLEAN, "合計"], rows)]
    if unseen:
        rows = [
            [
                f"{NAMES[g]}（{len(m)} 次）",
                *(pct(avg(m, k)) for k in ("fpr_own", "tpr_own", "tpr_at_fpr1")),
                f"{avg(m, 'auroc'):.4f}",
            ]
            for g, m in unseen.items()
        ]
        out += ["沒看過的攻擊（6 類平均），只列、不拿來挑：", "", *table(head, rows)]
    if last:
        rows = []
        for g in CANDIDATES:
            m = list(last["models"][g].values())
            numbers = [*(pct(avg(m, k)) for k in keys), f"{avg(m, 'auroc10'):.4f}"]
            rows.append([NAMES[g], *numbers, *(v["verdict"] for v in last["items"][g].values())])
        out += ["改用最後一步的存檔（不靠標籤挑），只列、不拿來挑：", ""]
        out += table([*head, *names], rows)
    return "\n".join(out)


def judge(args):
    if args.out.exists():
        raise MockError(f"停止：{args.out} 已經存在，不覆蓋")
    scores, labels = load_scores(args.scores)
    items = {g: {} for g in CANDIDATES}
    for label, files in FILE_SETS.items():
        found = by_group(scores, labels, files)
        for g in CANDIDATES:
            items[g][label] = five_items(found[g], found[LABELS], found[NONE], files)
    models, chosen, unseen, last = by_group(scores, labels), choose(items), None, None
    if args.last:
        final, same = load_scores(args.last, last=True)
        if not np.array_equal(same, labels):
            raise MockError("停止：兩次打分的窗不一樣")
        found = by_group(final, labels)
        five = {g: five_items(found[g], found[LABELS], found[NONE]) for g in CANDIDATES}
        last = {"models": found, "items": five}
    if args.unseen:
        old, same = load_scores(args.unseen, unseen=True)
        if not np.array_equal(same, labels):
            raise MockError("停止：兩次打分的窗不一樣")
        unseen = unseen_rows(scores, old, labels)
    args.out.mkdir(parents=True)
    result = {"chosen": chosen, "items": items, "models": models, "unseen": unseen, "last": last}
    result["script_sha256"] = retest.sha(__file__)
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    (args.out / "result.json").write_text(text + "\n", encoding="utf-8")
    words = readme(models, items, chosen, unseen, last)
    (args.out / "README.md").write_text(words, encoding="utf-8")
    print(words)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    j = ops.add_parser("jobs")
    j.add_argument("--smoke", action="store_true", help="三種新的訓練各試跑 4 步")
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True)
    i.add_argument("--to", type=Path, default=RUNS / NEW_ROOT / "inputs")
    s = ops.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--unseen", action="store_true", help="改成藏起一類的 96 個舊模型")
    s.add_argument("--last", action="store_true", help="改用最後一步的存檔")
    s.add_argument("--smoke", action="store_true", help="只替一個已經有的模型打分")
    g = ops.add_parser("judge")
    g.add_argument("--scores", type=Path, required=True)
    g.add_argument("--unseen", type=Path, help="藏起一類的分數，只列")
    g.add_argument("--last", type=Path, help="最後一步存檔的分數，只列")
    g.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"jobs": jobs, "inputs": inputs, "score": score, "judge": judge}[args.op](args)


if __name__ == "__main__":
    main()
