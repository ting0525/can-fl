"""定案前補的數據（2.3-23）：兩個小實驗，和幾組不用重練的數字。只在模擬考上算成績。

    PYTHONPATH=src:scripts python scripts/student_supplement.py jobs [--smoke]      # 10 次訓練
    PYTHONPATH=src:scripts python scripts/student_supplement.py inputs --name <模型>  # 訓練前記檔
    PYTHONPATH=src:scripts python scripts/student_supplement.py score --out <分數>    # 要顯示卡
    PYTHONPATH=src:scripts python scripts/student_supplement.py report --supp <分數> \\
        --lead <2.3-21 的分數> --why <2.3-20 的分數> --base <2.3-19 的分數> --out <結果>

規則寫在 docs/steps/2.3-23-student-supplement.md，訓練以前就寫好。考卷的窗不拿來打分、不算成績；
這裡的數字不進期末考，也不改 2.3-22 的名單和規則。

- ``S1+dense-attack1-weighted`` 種子 0～4：跟 2.3-21 的 ``S1+dense-attack1`` 一樣，只多
  ``--score-weight teacher-top``。
- ``S1+dense-normal`` 種子 0～4：知識包只留正常窗（``--pack-subset normal``），不加權。
- ``score`` 替 75 個模型打分：上面 10 個，和 2.3-22 練的 65 個（``student_final.names()``）。
  另外把 1,508 個正常窗的起訖時間存成 ``clean-times.npz``（``windows.npz`` 要跟舊的完全一樣，
  所以不放進去）。
- ``report`` 只用 numpy。只有「一」和「一之二」有判定；其他的只列數字。
"""

import argparse
import functools
import json
import re
import sys
from pathlib import Path

import numpy as np
import student_final as final
import student_gates as sg
import student_lead as lead
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli
import student_teacher_compare as compare
import student_why as why

from canfl.student import gates as G
from canfl.student import tables

RUNS = rr_jobs.RUNS
ROOT = "student-supp-20261231"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-supp-smoke-20261231"
SEEDS = G.SEEDS
WEIGHTED = "S1+dense-attack1-weighted"
NORMAL = "S1+dense-normal"  # 知識包沒有攻擊
PLAIN = "S1+dense-attack1"  # 2.3-21：一樣的知識包，沒有加權
FIVE = "S1+dense-attack5"  # 2.3-21：攻擊佔 5%
FULL, FEAT, LABELS, NONE = "S1+dense", "main-dense", "C", "S1"
# 登記的加權。數字跟 fm_train 一樣（測試會比對）；那個模組會匯入 torch，所以這裡另外寫
HOW = "teacher-top"
WEIGHT_SHARE, WEIGHT_MASS = 0.05, 0.176
WINDOWS, ATTACKS, TOP = 6817, 68, 341
NORMALS = 6749  # 知識包裡的正常窗
WEIGHTS = (3.51845, 0.86739)
ATTACK_SHARE, ATTACK_SEED = 0.01, 2315
TOP_UID = "score_weight_top_uid_sha256"
WEIGHT_FIELDS = ("score_weight", "score_weight_top_windows", "score_weight_values", TOP_UID)
SOURCES = ("pack", "pack_uid_sha256", "pack_fm_sha256", "local_uid_sha256")
HEX64 = re.compile(r"[0-9a-f]{64}")
# 組別: (額外的參數, 會讀的知識包檔)。答案（msg_nll）、抽窗（labels）、加權（fm_scores）
TRAIN = {
    WEIGHTED: (
        f"--pack-subset attack1 --score-weight {HOW}",
        (*final.PACK_FILES, "fm_scores.npz", "labels.npz"),
    ),
    NORMAL: ("--pack-subset normal", (*final.PACK_FILES, "labels.npz")),
}
TIMES = "clean-times.npz"  # 攻擊開始前那些正常窗的起訖時間

BEFORE_SCORES = lead.CHECKPOINTS[0]  # 第 10,557 步：還沒開始教分數
SUPPORT, NO_HELP = "支持", "沒有確立幫助"
WORDS = {
    SUPPORT: "攻擊很少的時候，加大老師模型高分窗的權重，同樣誤報下抓得比較多",
    NO_HELP: "照實寫成限制",
}
WORSE, NO_DIFFERENCE = "反而比較差", "看不出差別"
NORMAL_WORDS = {
    SUPPORT: "知識包裡沒有攻擊，學老師模型的分數還是比只練填空好",
    WORSE: "知識包裡沒有攻擊的時候，學老師模型的分數比只練填空差",
    NO_DIFFERENCE: "區間包含 0",
}
ONE_BY_ONE = "每一窗各自判一次、沒有做連續幾窗才報的後處理"
AFTERWARDS = "事後看的，不能拿來改切點"
REHEARSAL = "模擬考是拿來挑存檔的，偏樂觀，只是預演"
EXAM_ONLY = "正式判定只看期末考"
KEYS = {  # 指標: (表頭, 是不是比例)
    "fpr_own": ("攻擊開始前誤報", True),
    "tpr10_own": ("偵測率（原門檻）", True),
    "tpr10_at_fpr1": ("誤報 1% 時的偵測率", True),
    "auroc10": ("AUROC", False),
}
THRESHOLDS = {"threshold_fpr1": "誤報 1% 的門檻值", "threshold_own": "原本門檻的值"}
COMPONENTS = {"head": "只用分數頭", "fill": "只用填空", "max": "兩個取大的（現行做法）"}
TEACHER, TABLES = final.TEACHER, final.TABLES
TITLES = {TEACHER: "老師模型教", TABLES: "兩張表教", NONE: "只練填空（`S1`）"}
PAIRS = ((TEACHER, TABLES), (TEACHER, NONE), (TABLES, NONE))  # 差＝前 減 後


class SuppError(SystemExit):
    """輸入不對：停下來，不給數字。"""


# ---- 訓練清單 ----


def names():
    """{名稱: (組別, 種子)}，要訓練的 10 個。"""
    return {f"{g}-M-s{s}": (g, s) for g in TRAIN for s in SEEDS}


def is_weighted(name):
    return name in names() and names()[name][0] == WEIGHTED


def train_line(name, trial=False):
    group, seed = names()[name]
    root = TRIAL if trial else RUNS / ROOT
    record = f"{rr_jobs.env()} scripts/student_supplement.py inputs --name {name}"
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_train",
        f"--group {FULL} --size M --seed {seed} --schedule T",
        f"--shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--pack {mock.PACK} --out {root}/runs/{name}",
        TRAIN[group][0],
        "--select-scale percentile",
    ]
    if trial:
        parts.append("--smoke")
    return rr_jobs.line(name, f"{record} --to {root}/inputs && {' '.join(parts)}")


def jobs(args):
    chosen = [f"{g}-M-s0" for g in TRAIN] if args.smoke else names()
    print("\n".join(train_line(n, args.smoke) for n in chosen))


def describe_inputs(name, base=RUNS, digest=retest.sha):
    """這一次訓練會讀的檔和 sha256。

    知識包的窗、標籤、窗分數、manifest 要跟 12/28 記下的一樣；其他的（每條訊息的分數、shared、
    校準窗）要跟 2.3-21 的 ``S1+dense-attack1``、同一個種子訓練前記下的一樣。
    """
    group, seed = names()[name]
    shared = base / rr_jobs.SHARED.relative_to(RUNS)
    pack = base / mock.PACK.relative_to(RUNS)
    paths = {"calibration": base / rr_jobs.CALIBRATION.relative_to(RUNS)}
    paths |= {f"shared/{f}": shared / f for f in tables_cli.SHARED_FILES}
    paths |= {f"pack/{f}": pack / f for f in TRAIN[group][1]}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    known = base / tables_cli.PACKS.relative_to(RUNS) / "all/manifest.json"
    want = retest.read_json(known)["source_pack_sha256"]
    checked = [f for f in final.OLD_FILES if f"pack/{f}" in files]
    wrong = [f for f in checked if files[f"pack/{f}"]["sha256"] != want[f]]
    if wrong:
        raise SuppError(f"停止：知識包的 {'、'.join(wrong)} 跟 12/28 記下的不一樣")
    old = retest.read_json(base / lead.ROOT / "inputs" / f"{PLAIN}-M-s{seed}.json")["files"]
    same = [k for k in files if k != "pack/fm_scores.npz"]  # 那一次沒有讀 fm_scores
    wrong = [k for k in same if files[k]["sha256"] != old[k]["sha256"]]
    if wrong:
        raise SuppError(f"停止：{'、'.join(wrong)} 跟 2.3-21 的 {PLAIN} 不一樣")
    return {"name": name, "group": group, "seed": seed, "files": files}


def inputs(args):
    if args.name not in names():
        raise SuppError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    try:
        found = describe_inputs(args.name, RUNS)
    except (OSError, KeyError) as e:
        raise SuppError(f"停止：{args.name} 的輸入檔讀不到或缺欄位：{e!r}") from e
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if retest.read_json(path) != found:
            raise SuppError(f"停止：{path} 記下的檔跟現在的不一樣")
        print(f"{args.name}：輸入檔沒有變", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{args.name}：記下 {path}", flush=True)


# ---- 打分 ----


def all_runs():
    """{名稱: 資料夾}，相對於 ``student-road/runs``：這次的 10 個，和 2.3-22 的 65 個。"""
    out = {n: f"{ROOT}/runs/{n}" for n in names()}
    return out | {n: f"{final.ROOT}/runs/{n}" for n in final.names()}


def identity(name):
    if name in names():
        source, family, (group, seed) = TEACHER, None, names()[name]
    else:
        (source, family, seed), group = final.names()[name], final.GROUP
    return {"group": group, "score_source": source, "held_family": family, "seed": seed}


def expected(name):
    """訓練紀錄裡應該看到的設定。排程跟 ``S1+dense`` 一樣，從 ``student_lead`` 拿。"""
    want = lead.expected(PLAIN)
    if is_weighted(name):
        weight = {"score_weight": HOW, "score_weight_top_windows": TOP}
        return want | weight | {"seed": names()[name][1]}
    if name in names():
        only = {"pack_subset": "normal", "pack_windows": NORMALS, "pack_attack_windows": 0}
        return want | only | {"seed": names()[name][1]}
    want = {k: v for k, v in want.items() if k not in lead.SUBSET_FIELDS}
    _, family, seed = final.names()[name]
    return want | {"group": final.GROUP, "held_family": family, "seed": seed}


def pack_of(base, name):
    if name in names():
        return base / mock.PACK.relative_to(RUNS)
    source, family, _ = final.names()[name]
    return final.pack_path(source, family, base)


def check_settings(config, name):
    want = expected(name)
    # 沒有記錄也要算錯：「沒有這個欄位」跟「記的是空的」不一樣
    bad = [
        f"{k}：{config.get(k, '沒有記錄')}，應該是 {v}"
        for k, v in want.items()
        if k not in config or config[k] != v
    ]
    if is_weighted(name):
        bad += lead.check_families(config.get(lead.FAMILIES), ATTACKS)
        values = config.get("score_weight_values")
        if (
            not isinstance(values, list)
            or not all(type(x) is float for x in values)
            or len(values) != len(WEIGHTS)
            or not np.allclose(values, WEIGHTS, rtol=0, atol=1e-5)
        ):
            bad.append(f"score_weight_values：{values}，應該是 {list(WEIGHTS)}")
        if not HEX64.fullmatch(str(config.get(TOP_UID))):
            bad.append(f"{TOP_UID}：{config.get(TOP_UID)}，應該是 64 碼")
    else:
        fields = [k for k in (*lead.SUBSET_FIELDS, *WEIGHT_FIELDS) if k not in want]
        bad += [f"{k}：{config[k]}，這一組不該有這個欄位" for k in fields if k in config]
    if config.get("exclude_dev_recordings", "沒有記錄") not in (None, []):
        bad.append(f"exclude_dev_recordings：{config.get('exclude_dev_recordings', '沒有記錄')}")
    if not lead.COMMIT.fullmatch(str(config.get("commit"))):
        bad.append(f"提交編號不對：{config.get('commit')}")
    if retest.GPU not in str(config.get("gpu")):
        bad.append(f"顯示卡是 {config.get('gpu')}")
    return bad


def check_sources(base, config, name):
    """訓練紀錄裡的知識包和本地窗，要是登記的那一份。"""
    pack = pack_of(base, name)
    made = retest.read_json(pack / "manifest.json")
    shared = retest.read_json(base / rr_jobs.SHARED.relative_to(RUNS) / "manifest.json")
    want = {
        "pack_uid_sha256": made["window_uid_sha256"],
        "pack_fm_sha256": made["fm_sha256"],
        "local_uid_sha256": shared["local_uid_sha256"],
    }
    bad = [f"{k}：{config.get(k)}，應該是 {v}" for k, v in want.items() if config.get(k) != v]
    if Path(str(config.get("pack"))) != pack:
        bad.append(f"pack：{config.get('pack')}，應該是 {pack}")
    return bad


def check_reference(base, config, name):
    """其他的設定（學習率、亂數種子、參數量、本地窗數…）要跟同種子的舊模型一樣。

    這次的 10 個比 2.3-21 的 ``S1+dense-attack1``；另外 65 個比 2.3-19 的 ``S1+dense``。
    """
    seed = expected(name)["seed"]
    run = lead.all_runs()[PLAIN, seed] if name in names() else mock.run_path(FULL, seed)
    old = retest.read_json(base / run / "config.json")
    skip = {*expected(name), *SOURCES, *WEIGHT_FIELDS, "commit", "gpu", "exclude_dev_recordings"}
    if not is_weighted(name):
        skip |= set(lead.SUBSET_FIELDS)  # 本來就不同；不該有的欄位，``check_settings`` 已經擋了
    return [
        f"{k}：{config.get(k, '沒有記錄')}，{run} 是 {old.get(k, '沒有記錄')}"
        for k in sorted((set(config) | set(old)) - skip)
        if k not in config or k not in old or config[k] != old[k]
    ]


def check_selection(metrics, family):
    """挑存檔的成績只能用沒藏起來的類別（跟 ``fm_train.auc_metrics`` 的 ``ignore`` 一樣）。"""
    held = set(compare.classes_of(family)) if family else set()
    kept = set(G.CLASSES10.values()) - held

    def right(row):
        found = row["per_class"]
        return set(found) == kept and abs(np.mean(list(found.values())) - row["macro_auc"]) < 1e-9

    wrong = [
        step
        for step, row in metrics["development"].items()
        if set(row["components"]) != {"fill", "head"}
        or not all(map(right, (row, *row["components"].values())))
    ]
    bad = []
    if wrong:
        bad.append(f"development：第 {'、'.join(wrong)} 步的成績不是只用該用的 {len(kept)} 類算的")
    found = {how: set(x) for how, x in metrics["held_family_development"].items()}
    if found != ({"max": held, "mean": held} if family else {}):
        bad.append(f"held_family_development：{found}，藏起來的應該是 {sorted(held)}")
    return bad


def check_record(base, name, digest):
    """訓練前記下的檔，要等於現在重算的。"""
    module = sys.modules[__name__] if name in names() else final
    record = base / module.ROOT / "inputs" / f"{name}.json"
    if not record.is_file():
        return ["沒有訓練前記下的檔"]
    try:
        now = module.describe_inputs(name, base, digest)
    except (OSError, KeyError, SystemExit) as e:
        return [f"輸入檔不對：{e}"]
    return [] if retest.read_json(record) == now else ["訓練前記下的檔跟現在的不一樣"]


def check_model(base, name, digest=retest.sha):
    """一個模型 → (第幾步, 三個檔的 sha256, 問題)。不印也不回傳成績。"""
    path = base / all_runs()[name]
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, None, [f"沒有 {'、'.join(absent)}"]
    try:
        config = retest.read_json(path / "config.json")
        metrics = retest.read_json(path / "metrics.json")
        bad = check_settings(config, name)
        bad += check_sources(base, config, name)
        bad += check_reference(base, config, name)
        bad += lead.check_training(config, metrics, PLAIN)
        bad += check_selection(metrics, expected(name)["held_family"])
        bad += check_record(base, name, digest)
        dev = metrics["development"]
        if not dev:
            return None, None, [*bad, "development：一個存檔的成績都沒有"]
        step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
        chosen = metrics["selected_step"]
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as e:
        return None, None, [f"訓練紀錄讀不到或缺欄位：{e!r}"]
    if step != chosen or not (path / f"step-{step}.pt").is_file():
        return None, None, [*bad, "選到的存檔不對，或檔案不見了"]
    files = {
        "config_sha256": path / "config.json",
        "metrics_sha256": path / "metrics.json",
        "checkpoint_sha256": path / f"step-{step}.pt",
    }
    return step, {k: retest.sha(p) for k, p in files.items()}, bad


def plan_models(base, smoke=False):
    out, wrong, digest = {}, [], functools.cache(retest.sha)  # 很多模型共用的檔只讀一次
    for name, run in all_runs().items():
        if smoke and not (base / run / "metrics.json").is_file():
            continue
        step, hashes, bad = check_model(base, name, digest)
        if bad:
            wrong.append(f"{run}：{'；'.join(bad)}")
            continue
        out[run] = identity(name) | {"step": step} | hashes
        if is_weighted(name):  # 報表要用，那時候讀不到訓練紀錄
            config = retest.read_json(base / run / "config.json")
            out[run] |= {k: config[k] for k in (lead.FAMILIES, TOP_UID)}
            pack = pack_of(base, name)
            out[run]["pack_sha256"] = {f: digest(pack / f) for f in TRAIN[WEIGHTED][1]}
    tops = {x[TOP_UID] for x in out.values() if TOP_UID in x}
    if len(tops) > 1:
        wrong.append(f"{WEIGHTED}：各個種子的 {TOP_UID} 不一樣，{sorted(tops)}")
    if wrong:
        raise SuppError("停止：\n" + "\n".join(wrong))
    if not out:
        raise SuppError("停止：還沒有練好的模型")
    return dict(list(out.items())[:1]) if smoke else out


def window_times(context, found):
    """模擬考組每個偽裝檔、攻擊開始前的正常窗：第一條和最後一條訊息的時間（秒，從錄製開始算）。

    ``found``：``mock.clean_index`` 找到的窗。切窗跟它一樣，只存這些窗的起訖時間。
    """
    from canfl.teacher import capture

    out = {}
    for s in context.segments:
        name = s.name.split("#")[0]
        if name in found:
            ts = np.asarray(s.frames.ts, np.float64)
            starts = capture.tile(len(ts), sg.WINDOW)[found[name][0]]
            out[f"{name}|start"] = ts[starts] - ts[0]
            out[f"{name}|end"] = ts[starts + sg.WINDOW - 1] - ts[0]
    return out


def save_times(out, times):
    """第一次打分以前存；中斷以後接著跑，要跟已經有的一樣。"""
    if not (out / TIMES).exists():
        retest.save_new(out, TIMES, times)
        return
    with np.load(out / TIMES, allow_pickle=False) as z:
        old = dict(z)
    if set(old) != set(times) or not all(np.array_equal(old[k], times[k]) for k in times):
        raise SuppError(f"停止：{out / TIMES} 跟這次的時間不一樣")


def score(args):
    """跟 ``student_lead.score`` 一樣，只換模型名單，另外存正常窗的起訖時間。

    ``mock.keep_only_mock`` 只留模擬考的窗。
    """
    lock_path = RUNS / retest.OLD_LOCK
    lock = retest.read_json(lock_path)
    models = plan_models(RUNS, args.smoke)

    import student_rerun_eval as rr  # 會匯入 torch

    rr.verify({**lock, "runs": []})
    windows, sets, vocab = retest.load_inputs(rr, rr_jobs.CALIBRATION, lock, smoke=True)
    meta = retest.read_json(rr.sft.META)
    context = rr.data.RoadWindows.load()
    found = mock.clean_index(context, meta)
    windows, sets = mock.keep_only_mock(windows, sets, found)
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
        "runs": models,
        "calibration_sha256": lock["calibration_sha256"],
        "old_lock_sha256": retest.sha(lock_path),
        "script_sha256": retest.sha(__file__),
    }
    retest.start(args.out, plan, windows)  # ``score_all`` 會再核對一次，當成接著跑
    save_times(args.out, window_times(context, found))
    retest.score_all(args.out, plan, windows, score_one)


# ---- 讀分數（只用 numpy） ----


def read_windows(folder):
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        return z["dev_label"], {n: z[f"clean|{n}|index"] for n in mock.CLEAN}


def read_run(folder, run, saved):
    path = folder / retest.score_file(run)
    if run not in saved or not path.is_file():
        raise SuppError(f"停止：{folder} 少了 {run} 的分數或記錄")
    if retest.sha(path) != saved[run]:
        raise SuppError(f"停止：{path} 跟打分時記下的不一樣")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def numbers(z, clean, labels):
    """``mock.metrics`` 的數字，加上誤報 1% 的門檻值（1,508 個正常窗裡第 16 高的分數）。"""
    fused = mock.fused_scores(z, clean)
    normal = np.sort(np.concatenate([fused["files"][n] for n in mock.CLEAN]))
    at1 = float(normal[-mock.rank_at_1_percent(len(normal))])
    return mock.metrics(fused, labels) | {"threshold_fpr1": at1}


def load_plain(folder):
    """2.3-21 沒加權的 5 個，重讀一次分數，多算誤報 1% 的門檻值。"""
    saved, (labels, clean) = retest.read_json(folder / "scores.json"), read_windows(folder)
    runs = {s: lead.all_runs()[PLAIN, s] for s in SEEDS}
    return {s: numbers(read_run(folder, run, saved), clean, labels) for s, run in runs.items()}


def read_times(folder):
    """{檔: 每一窗多長（秒）}：最後一條訊息的時間減第一條。"""
    if not (folder / TIMES).is_file():
        raise SuppError(f"停止：{folder} 沒有 {TIMES}")
    with np.load(folder / TIMES, allow_pickle=False) as z:
        times = dict(z)
    if set(times) != {f"{n}|{side}" for n in mock.CLEAN for side in ("start", "end")}:
        raise SuppError(f"停止：{folder / TIMES} 的欄位不對")
    out = {}
    for n, count in mock.CLEAN.items():
        start, end = times[f"{n}|start"], times[f"{n}|end"]
        if not start.shape == end.shape == (count,) or not np.isfinite([start, end]).all():
            raise SuppError(f"停止：{folder / TIMES} 裡 {n} 的窗數或時間不對")
        out[n] = end - start
        if not (out[n] > 0).all():
            raise SuppError(f"停止：{folder / TIMES} 裡 {n} 的窗數或時間不對")
    return out


def load_scores(folder):
    """（{名稱: 模擬考上的數字}, {名稱: 打分時記下的是誰}）。"""
    result = retest.read_json(folder / "result.json")
    saved = retest.read_json(folder / "scores.json")
    want = all_runs()
    if result["smoke"] or set(result["runs"]) != set(want.values()):
        raise SuppError(f"停止：{folder} 不是 {len(want)} 個模型的正式打分")
    infos = {name: result["runs"][run] for name, run in want.items()}
    wrong = [n for n, x in infos.items() if any(x.get(k) != v for k, v in identity(n).items())]
    if wrong:
        raise SuppError(f"停止：{folder} 記的組別、種子或藏起來的類別不對，{wrong}")
    labels, clean = read_windows(folder)
    out = {name: numbers(read_run(folder, run, saved), clean, labels) for name, run in want.items()}
    return out, infos


def component_numbers(z, clean, labels):
    """一個模型只用分數頭、只用填空、兩個取大的。單獨一個分數時，對齊和門檻的做法都不變：
    校準 A 半對齊、B 半第 99 百分位。"""
    parts = {c: {k: v for k, v in z.items() if k.endswith(f"|{c}")} for c in ("head", "fill")}
    if not all(parts.values()):
        raise SuppError("停止：分數檔要同時有分數頭和填空")
    return {c: mock.metrics(mock.fused_scores(parts.get(c, z), clean), labels) for c in COMPONENTS}


def component_models(base, before):
    """{教法: {種子: {分數: 數字}}}，``S1+dense``、``main-dense`` 各 10 次。

    種子在哪個資料夾，照 ``student_mock_exam``（``base``）和 ``student_why``（``before``）的名單。
    """
    out = {}
    for group in (FULL, FEAT):
        found = []
        for folder, runs in (
            (base, {s: run for (g, s, _), run in mock.all_runs().items() if g == group}),
            (before, {s: run for (g, s), run in why.all_runs().items() if g == group}),
        ):
            saved, (labels, clean) = retest.read_json(folder / "scores.json"), read_windows(folder)
            found.append(
                {
                    s: component_numbers(read_run(folder, run, saved), clean, labels)
                    for s, run in runs.items()
                }
            )
        out[group] = lead.join(*found, group)
    return out


# ---- 算（只用 numpy） ----


def pair(first, second, key):
    """同種子的兩邊和差（前 減 後），種子 0～4。比例都是 0～1，寫表格時才換成百分點。"""
    for models in (first, second):
        lead.need_seeds(models, SEEDS, "配對的")
    return {
        "first": [first[s][key] for s in SEEDS],
        "second": [second[s][key] for s in SEEDS],
        "diff": G.interval(G.paired(first, second, key)),
    }


def alarm_counts(models):
    """攻擊開始前的誤報窗數和比率，每一檔和合計。"""
    files = {n: sum(m["alarms"][n] for m in models.values()) for n in mock.CLEAN}
    of = {n: count * len(models) for n, count in mock.CLEAN.items()}
    files["合計"], of["合計"] = sum(files.values()), sum(of.values())
    return {n: {"alarms": files[n], "windows": of[n], "rate": files[n] / of[n]} for n in files}


def class_pairs(first, second):
    """每一類攻擊的偵測率，兩種門檻各一組配對。"""

    def of_class(models, name):
        return {s: m["per_class"][name] for s, m in models.items()}

    return {
        name: {
            key: pair(of_class(first, name), of_class(second, name), key)
            for key in ("tpr_at_fpr1", "tpr_own")
        }
        for name in G.CLASSES10.values()
    }


def countermeasure(weighted, plain, full):
    """一：加權 減 沒加權。只看誤報 1% 時的偵測率判定，其他只報。"""
    pairs = {k: pair(weighted, plain, k) for k in KEYS}
    ok = pairs["tpr10_at_fpr1"]["diff"]["low"] > G.TOL
    verdict = SUPPORT if ok else NO_HELP
    groups = {"weighted": weighted, "plain": plain, "full": full}
    per_class = class_pairs(weighted, plain)
    for name, found in per_class.items():
        for key, x in found.items():
            x["full"] = [full[s]["per_class"][name][key] for s in SEEDS]
    return {
        "verdict": verdict,
        "words": WORDS[verdict],
        "weighted_minus_plain": pairs,
        "report_only": {
            "false_alarms": {g: alarm_counts(m) for g, m in groups.items()},
            "false_alarms_per_seed": {
                g: {n: [groups[g][s]["alarms"][n] for s in SEEDS] for n in mock.CLEAN}
                for g in ("weighted", "plain")
            },
            "thresholds": {k: pair(weighted, plain, k) for k in THRESHOLDS},
            "full_minus_weighted": {k: pair(full, weighted, k) for k in KEYS},
            "per_class": per_class,
        },
    }


def no_attack(normal, none):
    """一之二：知識包沒有攻擊 減 只練填空。只看誤報 1% 時的偵測率判定，其他只報。"""
    pairs = {k: pair(normal, none, k) for k in KEYS}
    ci = pairs["tpr10_at_fpr1"]["diff"]
    if ci["low"] > G.TOL:
        verdict = SUPPORT
    elif ci["high"] < -G.TOL:
        verdict = WORSE
    else:
        verdict = NO_DIFFERENCE
    return {
        "verdict": verdict,
        "words": NORMAL_WORDS[verdict],
        "normal_minus_S1": pairs,
        "report_only": {
            "false_alarms": {"normal": alarm_counts(normal), "S1": alarm_counts(none)},
            "per_class": class_pairs(normal, none),
        },
    }


def shares(normal, plain, weighted, five, full):
    """知識包裡攻擊佔多少，各 5 次平均排在一起。只列。"""
    rows = {
        f"0%（`{NORMAL}`）": normal,
        f"1%（`{PLAIN}`）": plain,
        f"1%，加權（`{WEIGHTED}`）": weighted,
        f"5%（`{FIVE}`）": five,
        f"17.6%，整份（`{FULL}`，種子 0～4）": full,
    }
    for title, models in rows.items():
        lead.need_seeds(models, SEEDS, title)
    return {t: {"runs": len(m)} | {k: why.mean(m, k) for k in KEYS} for t, m in rows.items()}


def per_minute(lengths, groups):
    """二戊：每分鐘幾窗 × 誤報率 ＝ 每分鐘幾次警報。

    ``lengths``：{檔: 每一窗多長（秒）}；每一檔用自己的中位數，合計用全部窗的中位數。
    ``groups``：{名稱: {種子: 數字}}，只用每一檔的誤報窗數。
    """
    every = lengths | {"合計": np.concatenate([lengths[n] for n in mock.CLEAN])}
    window = {}
    for n, x in every.items():
        seconds = float(np.median(x))
        window[n] = {"windows": len(x), "median_seconds": seconds, "per_minute": 60 / seconds}
    models = {}
    for title, found in groups.items():
        counts = alarm_counts(found)
        for n, x in counts.items():
            x["alarms_per_minute"] = window[n]["per_minute"] * x["rate"]
        models[title] = {"runs": len(found), "files": counts}
    return {"note": ONE_BY_ONE, "window": window, "models": models}


def kept_windows(is_attack):
    """1% 那一份知識包留哪些窗，跟 ``fm_train.attack_subset`` 一樣。"""
    attack = np.asarray(is_attack).astype(bool)
    normals, attacks = np.flatnonzero(~attack), np.flatnonzero(attack)
    count = round(len(normals) * ATTACK_SHARE / (1 - ATTACK_SHARE))
    picked = np.random.default_rng(ATTACK_SEED).choice(attacks, count, replace=False)
    return np.sort(np.concatenate([normals, picked]))


def top_windows(window_score, uids):
    """老師模型窗分數最高的 5%，跟 ``fm_train.teacher_top_weights`` 一樣：同分的，編號小的先。"""
    order = np.lexsort((uids, -np.asarray(window_score, np.float64)))
    return np.sort(order[: round(WEIGHT_SHARE * len(order))])


def exposure(in_top, attacks, windows, top):
    """攻擊佔全部權重的比例：（高分組的攻擊窗 × 高權重 ＋ 其他攻擊窗 × 低權重）÷ 總窗數。"""
    high = WEIGHT_MASS * windows / top
    low = (1 - WEIGHT_MASS) * windows / (windows - top)
    return (in_top * high + (attacks - in_top) * low) / windows


def afterwards(pack, infos):
    """最高 341 窗裡有幾個真的攻擊。讀 ``labels.npz``，只在訓練完、出報表的時候。"""
    infos = [infos[n] for n in names() if is_weighted(n)]
    for info in infos:
        for f in ("fm_scores.npz", "labels.npz"):
            if retest.sha(pack / f) != info["pack_sha256"][f]:
                raise SuppError(f"停止：{pack / f} 跟訓練時用的不一樣")
    with np.load(pack / "fm_scores.npz", allow_pickle=False) as z:
        uids, scores = z["window_uid"], z["score_top5"]
    with np.load(pack / "labels.npz", allow_pickle=False) as z:
        same, attack, family = z["window_uid"], z["is_attack"].astype(bool), z["family"]
    if not np.array_equal(uids, same):
        raise SuppError("停止：fm_scores.npz 和 labels.npz 的窗不一樣")
    keep = kept_windows(attack)
    top = top_windows(scores[keep], uids[keep])
    attack, family = attack[keep], family[keep].astype(str)
    chosen = np.isin(np.arange(len(keep)), top)
    if (len(keep), int(attack.sum()), len(top)) != (WINDOWS, ATTACKS, TOP):
        raise SuppError(f"停止：重算是 {len(keep)} 窗、攻擊 {attack.sum()}、最高 {len(top)}")
    kinds = sorted(set(family[attack].tolist()))
    kept = {k: int((attack & (family == k)).sum()) for k in kinds}
    digest = tables.digest(uids[keep][top])
    if any(x[lead.FAMILIES] != kept or x[TOP_UID] != digest for x in infos):
        raise SuppError("停止：重算出來留下的窗或最高的窗，跟訓練時記下的不一樣")
    in_top = int((attack & chosen).sum())
    return {
        "note": AFTERWARDS,
        "windows": WINDOWS,
        "top_windows": TOP,
        "attack_windows": ATTACKS,
        "attack_in_top": in_top,
        "families": {
            k: {"kept": n, "in_top": int((attack & chosen & (family == k)).sum())}
            for k, n in kept.items()
        },
        "attack_share_of_windows": ATTACKS / WINDOWS,
        "attack_share_of_weight": exposure(in_top, ATTACKS, WINDOWS, TOP),
        "attack_share_of_weight_if_all_in_top": exposure(ATTACKS, ATTACKS, WINDOWS, TOP),
    }


def rehearsal(base):
    """二乙：四項標準在模擬考上的逐次數字。"""
    dense, labels, none = base[FULL], base[LABELS], base[NONE]
    return {
        "note": REHEARSAL,
        "auroc10_vs_C": pair(dense, labels, "auroc10"),
        "auroc10_vs_S1": pair(dense, none, "auroc10"),
        "tpr10_at_fpr1_vs_S1": pair(dense, none, "tpr10_at_fpr1"),
        "tpr10_own_vs_S1": pair(dense, none, "tpr10_own"),
        "fpr_own_vs_C": pair(dense, labels, "fpr_own"),
    }


def selected_steps(infos, base_runs):
    """二丙：{教法: {種子: 挑中的步數}}，這次的 75 個，加上 2.3-19 打分時記下的四種。"""
    out = {}
    for name, info in infos.items():
        out.setdefault(name.removesuffix(f"-M-s{info['seed']}"), {})[info["seed"]] = info["step"]
    for group in (FULL, FEAT, LABELS, NONE):
        runs = {s: run for (g, s, _), run in mock.all_runs().items() if g == group}
        out[group] = {s: base_runs[run]["step"] for s, run in runs.items()}
    for group, steps in out.items():
        lead.need_seeds(steps, SEEDS, group)
    early = [f"{g}-M-s{s}" for g, x in out.items() for s in SEEDS if x[s] == BEFORE_SCORES]
    steps = {g: {str(s): x[s] for s in SEEDS} for g, x in out.items()}
    return {"steps": steps, f"at_step_{BEFORE_SCORES}": early}


def by_source(models):
    """65 個模型分成 {(分數是誰給的, 藏起來的類別): {種子: 數字}}。"""
    out = {}
    for name, (source, family, seed) in final.names().items():
        out.setdefault((source, family), {})[seed] = models[name]
    return out


def family_rate(model, family):
    """這一類在誤報 1% 時的偵測率；有注入也有偽裝的，兩種各算再平均。"""
    found = [model["per_class"][n]["tpr_at_fpr1"] for n in compare.classes_of(family)]
    return float(np.mean(found))


def held_out(sources, none):
    """二丁 B2：每個種子先平均 6 類，再同種子相減。"""
    rates = {NONE: {s: {f: family_rate(none[s], f) for f in rr_jobs.FAMILIES} for s in SEEDS}}
    for source in (TEACHER, TABLES):
        for f in rr_jobs.FAMILIES:
            lead.need_seeds(sources[source, f], SEEDS, f"{TITLES[source]}、藏起 {f}")
        rates[source] = {
            s: {f: family_rate(sources[source, f][s], f) for f in rr_jobs.FAMILIES} for s in SEEDS
        }
    means = {
        g: {s: {"mean6": float(np.mean(list(row.values())))} for s, row in x.items()}
        for g, x in rates.items()
    }
    return {
        "note": EXAM_ONLY,
        "per_seed": {g: [x[s]["mean6"] for s in SEEDS] for g, x in means.items()},
        "per_seed_and_family": {g: {str(s): row for s, row in x.items()} for g, x in rates.items()},
        "pairs": {f"{a}-{b}": pair(means[a], means[b], "mean6") for a, b in PAIRS},
        "families": {
            f: {f"{a}-{b}": pair(rates[a], rates[b], f) for a, b in PAIRS} for f in rr_jobs.FAMILIES
        },
    }


# ---- 寫表格 ----


def show(value, is_rate):
    return f"{100 * value:.1f}%" if is_rate else f"{value:.4f}"


def show_diff(ci, is_rate):
    return sg.ci_text(sg.pp(ci), 2) if is_rate else sg.ci_text(ci)


def mean_row(title, models):
    """``models``：{種子: 數字}。"""
    cells = [show(why.mean(models, k), rate) for k, (_, rate) in KEYS.items()]
    return [title, len(models), *cells]


def pair_rows(what, names_, found, is_rate):
    """三列：前、後、差，每個種子一欄，最後是平均（差的還有區間）。"""
    rows = []
    for title, side in zip(names_, ("first", "second"), strict=True):
        values = found[side]
        cells = [show(x, is_rate) for x in (*values, float(np.mean(values)))]
        rows.append([what, title, *cells])
    scale, digits = (100, 2) if is_rate else (1, 4)
    cells = [f"{scale * x:+.{digits}f}" for x in found["diff"]["diffs"]]
    return [*rows, [what, "差（前 − 後）", *cells, show_diff(found["diff"], is_rate)]]


def pairs_table(rows):
    head = ["指標", "誰", *(f"種子 {s}" for s in SEEDS), "平均 [區間]"]
    return mock.table(head, rows, right=2)


def class_table(per_class, sides, titles):
    """每一類攻擊的偵測率：各 5 次平均，和配對差。"""
    rows = []
    for name, x in per_class.items():
        cells = []
        for key in ("tpr_at_fpr1", "tpr_own"):
            cells += [show(np.mean(x[key][side]), True) for side in sides]
            cells.append(show_diff(x[key]["diff"], True))
        rows.append([f"`{name}`", *cells])
    head = [f"{w}，{t}" for w in ("誤報 1%", "原門檻") for t in (*titles, "差 [區間]")]
    return mock.table(["攻擊", *head], rows)


def alarm_table(false_alarms, titles):
    rows = []
    for g, found in false_alarms.items():
        cells = [
            f"{x['alarms']}／{x['windows']}（{show(x['rate'], True)}）" for x in found.values()
        ]
        rows.append([titles[g], *cells])
    return mock.table(["教法", *mock.CLEAN, "合計"], rows)


def readme_countermeasure(one, groups, after):
    out = ["## 一、對策實驗：照老師模型的窗分數加權", ""]
    out += [f"**{one['verdict']}**：{one['words']}。", ""]
    out += [
        "主要指標是誤報固定 1% 時的偵測率；同一個種子，加權 減 沒加權，5 個差，區間下限 > 0 才算。",
        "",
    ]
    sides = ("加權", "沒加權")
    main = one["weighted_minus_plain"]
    out += pairs_table(pair_rows(KEYS["tpr10_at_fpr1"][0], sides, main["tpr10_at_fpr1"], True))
    out += ["加權的方法不用攻擊標籤；但 1% 這份知識包本身是用標籤抽出來的。", ""]
    out += ["### 只報的數字", ""]
    head = ["教法（平均）", "次數", *(title for title, _ in KEYS.values())]
    titles = {
        "weighted": f"攻擊佔 1%，加權（`{WEIGHTED}`）",
        "plain": f"攻擊佔 1%，沒加權（`{PLAIN}`）",
        "full": f"整份知識包，攻擊佔 17.6%（`{FULL}`，種子 0～4）",
    }
    out += mock.table(head, [mean_row(titles[g], m) for g, m in groups.items()])
    rows = []
    for k in ("tpr10_own", "fpr_own", "auroc10"):
        rows += pair_rows(KEYS[k][0], sides, main[k], KEYS[k][1])
    out += pairs_table(rows)
    only = one["report_only"]
    out += ["攻擊開始前的誤報，5 次加起來（窗數／總窗數，比率）：", ""]
    out += alarm_table(only["false_alarms"], titles)
    out += ["每一次、每一檔的誤報窗數：", ""]
    rows = [
        [f"`{n}`", side, *x, sum(x)]
        for n in mock.CLEAN
        for side, x in zip(
            sides, (only["false_alarms_per_seed"][g][n] for g in ("weighted", "plain")), strict=True
        )
    ]
    out += mock.table(["檔", "誰", *(f"種子 {s}" for s in SEEDS), "合計"], rows, right=2)
    out += ["門檻有沒有被墊高（對齊以後的刻度：校準窗 A 半的中位數是 0，第 99 百分位是 1）：", ""]
    rows = []
    for k, title in THRESHOLDS.items():
        rows += pair_rows(title, sides, only["thresholds"][k], False)
    out += pairs_table(rows)
    out += ["跟整份知識包還差多少：", ""]
    rows = []
    for k, (title, rate) in KEYS.items():
        rows += pair_rows(title, ("整份知識包", "加權"), only["full_minus_weighted"][k], rate)
    out += pairs_table(rows)
    out += ["每一類攻擊的偵測率（5 次平均；差是加權 − 沒加權，百分點）：", ""]
    out += class_table(only["per_class"], ("first", "second", "full"), (*sides, "整份"))
    out += [f"### 最高 {TOP} 窗裡有什麼（{AFTERWARDS}）", ""]
    rows = [[f"`{k}`", x["kept"], x["in_top"]] for k, x in after["families"].items()]
    rows.append(["合計", after["attack_windows"], after["attack_in_top"]])
    out += mock.table(["攻擊（注入和偽裝合在一起）", "知識包裡", f"最高 {TOP} 窗裡"], rows)
    of_windows, of_weight, most = (
        f"{100 * after[f'attack_share_of_{k}']:.2f}%"
        for k in ("windows", "weight", "weight_if_all_in_top")
    )
    out += [
        f"- 攻擊佔窗數 {of_windows}；照權重算，佔 {of_weight}。",
        f"- 就算 {ATTACKS} 個攻擊窗全部在最高 {TOP} 窗裡，也只有 {most}，"
        "所以不能說「恢復了原本的攻擊比例」。",
        "- 算法：（高分組的攻擊窗 × 高權重 ＋ 其他攻擊窗 × 低權重）÷ 總窗數。",
        "",
    ]
    return out


def readme_no_attack(one):
    out = ["## 一之二、知識包完全沒有攻擊", ""]
    out += [f"**{one['verdict']}**：{one['words']}。", ""]
    out += [
        "主要指標是誤報固定 1% 時的偵測率；同一個種子，減 只練填空的 `S1`，看 5 個差的區間。",
        "",
    ]
    sides, main = ("沒有攻擊", "只練填空（`S1`）"), one["normal_minus_S1"]
    out += pairs_table(pair_rows(KEYS["tpr10_at_fpr1"][0], sides, main["tpr10_at_fpr1"], True))
    out += [
        f"知識包只留 {NORMALS:,} 個正常窗。這是用標籤把攻擊窗拿掉的，"
        "所以是控制比例的實驗，不是不用標籤的做法。",
        "",
    ]
    out += ["`S1` 比用分數教的少練 2,048 步，所以差有一部分可能是多練的關係。", ""]
    out += ["### 一之二只報的數字", ""]
    rows = []
    for k in ("tpr10_own", "fpr_own", "auroc10"):
        rows += pair_rows(KEYS[k][0], sides, main[k], KEYS[k][1])
    out += pairs_table(rows)
    only = one["report_only"]
    out += ["攻擊開始前的誤報，5 次加起來（窗數／總窗數，比率）：", ""]
    out += alarm_table(only["false_alarms"], dict(zip(("normal", "S1"), sides, strict=True)))
    out += ["每一類攻擊的偵測率（5 次平均；差是百分點）：", ""]
    return out + class_table(only["per_class"], ("first", "second"), sides)


def readme_per_minute(found):
    out = ["### 戊、攻擊開始前的誤報，換算成每分鐘幾次", ""]
    out += [f"**{found['note']}。**每分鐘幾窗 × 誤報率 ＝ 每分鐘幾次警報。", ""]
    names_ = {n: n if n == "合計" else f"`{n}`" for n in found["window"]}
    rows = [
        [names_[n], f"{x['windows']:,}", f"{x['median_seconds']:.4f}", f"{x['per_minute']:,.1f}"]
        for n, x in found["window"].items()
    ]
    out += mock.table(["檔", "正常窗", "一窗多長（秒，中位數）", "每分鐘幾窗"], rows)
    rows = [
        [title, x["runs"], show(x["files"]["合計"]["rate"], True)]
        + [f"{x['files'][n]['alarms_per_minute']:.2f}" for n in names_]
        for title, x in found["models"].items()
    ]
    out += mock.table(["每分鐘幾次警報", "次數", "誤報率（合計）", *names_.values()], rows)
    alarms = "、".join(str(n) for n in mock.TEACHER_ALARMS.values())
    out += [
        "- 一窗多長＝最後一條訊息的時間減第一條。每一檔用自己的中位數，合計用 1,508 窗的中位數。",
        f"- 老師模型的誤報窗數（{alarms}）是 2.3-19 登記時記下的，這次沒有重算。",
    ]
    return out


def readme(result, groups):
    out = ["# 定案前補的數據（2.3-23）", ""]
    out += ["只在模擬考上算成績，考卷的窗沒有拿來打分。規則在 2.3-23 的登記。", ""]
    out += ["這裡的數字不進期末考，也不改 2.3-22 的主判版本、名單和規則。", ""]
    out += ["區間＝5 個差的平均 ± 2.776 × 標準差 ÷ √5。比例的差是百分點，AUROC 不是。", ""]
    out += readme_countermeasure(result["一"], groups, result["一"]["afterwards"])
    out += readme_no_attack(result["一之二"])
    out += ["## 知識包裡攻擊佔多少，排在一起（只列數字）", ""]
    head = ["攻擊佔多少（平均）", "次數", *(title for title, _ in KEYS.values())]
    rows = [
        [title, x["runs"], *(show(x[k], rate) for k, (_, rate) in KEYS.items())]
        for title, x in result["攻擊比例"].items()
    ]
    out += mock.table(head, rows)
    out += ["## 二、不用重練的補充數字（只列數字）", ""]
    out += ["### 甲、分數頭和填空分開看", ""]
    head = ["教法，用哪個分數（平均）", "次數", *(title for title, _ in KEYS.values())]
    rows = [
        mean_row(f"`{g}`，{title}", {s: x[c] for s, x in found.items()})
        for g, found in result["二甲"].items()
        for c, title in COMPONENTS.items()
    ]
    out += mock.table(head, rows)
    out += ["單獨一個分數的門檻也是自己的：校準窗 A 半對齊，B 半第 99 百分位。", ""]
    out += [f"### 乙、四項標準在模擬考上的逐次數字（{REHEARSAL}）", ""]
    rows = []
    for key, what, other, rate in (
        ("auroc10_vs_C", "10 類 AUROC", LABELS, False),
        ("auroc10_vs_S1", "10 類 AUROC", NONE, False),
        ("tpr10_at_fpr1_vs_S1", "誤報 1% 時的偵測率", NONE, True),
        ("tpr10_own_vs_S1", "偵測率（原門檻）", NONE, True),
        ("fpr_own_vs_C", "攻擊開始前誤報", LABELS, True),
    ):
        sides = (f"`{FULL}`", f"`{other}`")
        rows += pair_rows(f"{what}，對 `{other}`", sides, result["二乙"][key], rate)
    out += pairs_table(rows)
    out += ["### 丙、每個模型挑中的步數", ""]
    steps, early = result["二丙"]["steps"], result["二丙"][f"at_step_{BEFORE_SCORES}"]
    mark = {BEFORE_SCORES: f"**{BEFORE_SCORES:,}** ◀"}
    rows = [[f"`{g}`", *(mark.get(n, f"{n:,}") for n in x.values())] for g, x in steps.items()]
    out += mock.table(["教法", *(f"種子 {s}" for s in SEEDS)], rows)
    found = "、".join(f"`{n}`" for n in early) or "沒有"
    out += [f"挑到第 {BEFORE_SCORES:,} 步的（◀，那時還沒開始教分數或標籤）：{found}。", ""]
    out += ["`S1` 從頭到尾都不教分數，這一步就是它的最後一步，只是一起標出來。", ""]
    out += [f"### 丁、需不需要老師模型，在模擬考上的樣子（{EXAM_ONLY}）", ""]
    out += ["B1：全部類型都教，只換「分數是誰給的」。", ""]
    rows = []
    for k, (title, rate) in KEYS.items():
        rows += pair_rows(title, (TITLES[TEACHER], TITLES[TABLES]), result["二丁"]["B1"][k], rate)
    out += pairs_table(rows)
    two = result["二丁"]["B2"]
    out += ["B2：被藏起來的那一類，在誤報 1% 時的偵測率。每個種子先平均 6 類，再同種子相減。", ""]
    rows = []
    for a, b in PAIRS:
        sides, found = (TITLES[a], TITLES[b]), two["pairs"][f"{a}-{b}"]
        rows += pair_rows(" 對 ".join(sides), sides, found, True)
    out += pairs_table(rows)
    out += ["每一類分開（5 次平均；差是百分點）：", ""]
    rows = []
    for f, x in two["families"].items():
        teacher, other = x[f"{TEACHER}-{TABLES}"], x[f"{TABLES}-{NONE}"]
        values = (teacher["first"], teacher["second"], other["second"])
        cells = [show(np.mean(v), True) for v in values]
        rows.append([f"`{f}`", *cells, *(show_diff(x[f"{a}-{b}"]["diff"], True) for a, b in PAIRS)])
    head = [*TITLES.values(), *(f"{TITLES[a]} − {TITLES[b]}" for a, b in PAIRS)]
    out += mock.table(["藏起來的類別", *head], rows)
    out += [
        "- 藏起一類的模型，挑存檔的時候沒有用那一類。`S1` 挑存檔時看過全部類型，這對 `S1` 有利。",
        "- `S1` 比用分數教的少練 2,048 步，所以跟它的差有一部分可能是多練的關係。",
        "",
    ]
    out += readme_per_minute(result["二戊"])
    return "\n".join(out) + "\n"


def report(args):
    if args.out.exists():
        raise SuppError(f"停止：{args.out} 已經存在，不覆蓋")
    folders = {"supp": args.supp, "lead": args.lead, "why": args.why, "base": args.base}
    base = mock.by_group(*mock.load_scores(args.base))
    why.load_scores(args.why)  # 只借它的檢查：是不是 2.3-20 的正式打分、檔案有沒有變
    five = lead.pick(lead.load_scores(args.lead)[0], FIVE)  # 順便檢查是不是 2.3-21 的正式打分
    models, infos = load_scores(args.supp)
    lead.same_windows(list(folders.values()))
    sources = by_source(models)
    new = {g: {s: models[f"{g}-M-s{s}"] for s in SEEDS} for g in TRAIN}
    groups = {"weighted": new[WEIGHTED], "plain": load_plain(args.lead), "full": base[FULL]}
    parts = component_models(args.base, args.why)
    alarms = {
        f"`{FULL}`（種子 0～9）": {s: x["max"] for s, x in parts[FULL].items()},
        f"只練填空（`{NONE}`，種子 0～4）": base[NONE],
        "老師模型自己": {0: {"alarms": mock.TEACHER_ALARMS}},
    }
    two = {k: pair(base[FULL], sources[TABLES, None], k) for k in KEYS}
    # 兩個判定都算完，才讀標籤做事後分析（它的結果不進任何判定）
    first, second = countermeasure(**groups), no_attack(new[NORMAL], base[NONE])
    result = {
        "一": first | {"afterwards": afterwards(args.pack, infos)},
        "一之二": second,
        "攻擊比例": shares(new[NORMAL], groups["plain"], new[WEIGHTED], five, base[FULL]),
        "二甲": parts,
        "二乙": rehearsal(base),
        "二丙": selected_steps(infos, retest.read_json(args.base / "result.json")["runs"]),
        "二丁": {"note": EXAM_ONLY, "B1": two, "B2": held_out(sources, base[NONE])},
        "二戊": per_minute(read_times(args.supp), alarms),
        "models": models,
        "scores_sha256": {k: retest.sha(p / "scores.json") for k, p in folders.items()},
        "windows_sha256": {k: retest.sha(p / "windows.npz") for k, p in folders.items()},
        "clean_times_sha256": retest.sha(args.supp / TIMES),
        "script_sha256": retest.sha(__file__),
    }
    words = readme(result, groups)
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    args.out.mkdir(parents=True)
    (args.out / "result.json").write_text(text + "\n", encoding="utf-8")
    (args.out / "README.md").write_text(words, encoding="utf-8")
    print(words)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    j = ops.add_parser("jobs")
    j.add_argument("--smoke", action="store_true", help="兩種各用種子 0 試跑 4 步")
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True)
    i.add_argument("--to", type=Path, default=RUNS / ROOT / "inputs")
    s = ops.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--smoke", action="store_true", help="只替一個已經練好的模型打分")
    r = ops.add_parser("report")
    r.add_argument("--supp", type=Path, required=True, help="這次 75 個模型的分數")
    r.add_argument("--lead", type=Path, required=True, help="2.3-21 的分數")
    r.add_argument("--why", type=Path, required=True, help="2.3-20 的分數")
    r.add_argument("--base", type=Path, required=True, help="2.3-19 挑出來的存檔的分數")
    r.add_argument("--pack", type=Path, default=mock.PACK, help="知識包，事後分析用")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"jobs": jobs, "inputs": inputs, "score": score, "report": report}[args.op](args)


if __name__ == "__main__":
    main()
