"""主版本改成「只教分數」以後補做的四組實驗（2.3-21）。只在模擬考上算成績。

    PYTHONPATH=src:scripts python scripts/student_lead.py jobs [--smoke]      # 28 次訓練
    PYTHONPATH=src:scripts python scripts/student_lead.py inputs --name <模型>  # 訓練前記檔
    PYTHONPATH=src:scripts python scripts/student_lead.py score --out <分數>    # 要顯示卡
    PYTHONPATH=src:scripts python scripts/student_lead.py report --scores <分數> \\
        --why <2.3-20 的分數> --base <2.3-19 的分數> --out <結果>

規則寫在 docs/steps/2.3-21-student-score-only.md，訓練以前就寫好。考卷的窗不拿來打分、不算成績。

- 實驗一 ``S1+pool`` 種子 3～9：跟 2.3-20 的 3 次合成 10 次，看好處是不是來自 128 個答案。
- 實驗二 ``S1+dense-unseen``／``S1+dense-matched``：跟 2.3-20 的乙同樣的兩份知識包，換成新教法。
- 實驗三 ``S1+dense-attack5``／``S1+dense-attack1``：知識包裡的攻擊只佔 5%、1%。
- 實驗四 ``S1+dense-nofill``：新教法，完全不練填空，總步數一樣。

``score`` 的輸出格式跟 ``student_mock_exam.py``、``student_why.py`` 一樣。``report`` 只用 numpy。
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli
import student_why as why

from canfl.student import gates as G

RUNS = rr_jobs.RUNS
ROOT = "student-lead-20261231"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-lead-smoke-20261231"
FIRST, THREE, TEN = why.FIRST, why.THREE, tuple(range(10))
POOL_SEEDS = (3, 4, 5, 6, 7, 8, 9)
SCORE, MSG = why.SCORE, why.MSG
SEEN, LABELS = (*MSG, "fm_scores.npz"), (*MSG, "labels.npz")

# 名稱: (白話, 訓練程式的組別, 種子, 額外的參數, 會讀的知識包檔)
TRAIN = {
    "S1+pool": ("一：分數頭一樣，只給整窗一個答案", "S1+pool", POOL_SEEDS, "", SCORE),
    "S1+dense-unseen": (
        "二：新教法，知識包只留老師模型沒練過的窗",
        "S1+dense",
        THREE,
        "--pack-subset unseen",
        SEEN,
    ),
    "S1+dense-matched": (
        "二的對照：新教法，一樣大小、隨機抽的知識包",
        "S1+dense",
        THREE,
        "--pack-subset matched",
        SEEN,
    ),
    "S1+dense-attack5": (
        "三：新教法，知識包的攻擊佔 5%",
        "S1+dense",
        FIRST,
        "--pack-subset attack5",
        LABELS,
    ),
    "S1+dense-attack1": (
        "三：新教法，知識包的攻擊佔 1%",
        "S1+dense",
        FIRST,
        "--pack-subset attack1",
        LABELS,
    ),
    "S1+dense-nofill": ("四：新教法，不練填空", "S1+dense-nofill", FIRST, "", MSG),
}
STEPS, SCORE_FROM = 12_605, 10_558  # schedule T：總步數、分數從第幾步開始教（有練填空的）
# 存檔的步數。跟 fm_train.schedule 一樣（測試會比對）；那個模組會匯入 torch，所以這裡另外寫
CHECKPOINTS = list(range(10_557, STEPS + 1, 128))  # 有練填空的：17 個
CHECKPOINTS_NOFILL = [*range(256, STEPS, 256), STEPS]  # 不練填空的：50 個
CALIBRATION_SEED = 2312
COMMIT = re.compile(r"[0-9a-f]{40}")
# 用子集的組，訓練紀錄裡應該有的窗數；沒用子集的，SUBSET_FIELDS 的欄位都不該出現
SUBSETS = {
    "S1+dense-unseen": {"pack_subset": "unseen", "pack_windows": 1910},
    "S1+dense-matched": {"pack_subset": "matched", "pack_windows": 1910},
    "S1+dense-attack5": {
        "pack_subset": "attack5",
        "pack_windows": 7104,
        "pack_attack_windows": 355,
    },
    "S1+dense-attack1": {
        "pack_subset": "attack1",
        "pack_windows": 6817,
        "pack_attack_windows": 68,
    },
}
FAMILIES = "pack_attack_families"  # 留下來的攻擊窗，每一類各幾窗；只有攻擊變少的兩組有
SUBSET_FIELDS = ("pack_subset", "pack_windows", "pack_attack_windows", FAMILIES)
FEWER = ("S1+dense-attack5", "S1+dense-attack1")
# 判定用的數字，登記在 2.3-21
MATCHED_LOW, MATCHED_HIGH = 0.05, 0.15  # 實驗二：對照組的誤報率平均
SMALL_TPR, SMALL_AUROC = 0.05, 0.01  # 實驗三：兩個都掉不到這麼多，算教得會
LARGE_TPR, LARGE_AUROC = 0.15, 0.03  # 實驗三：任何一個掉這麼多以上，算教不會
SUPPORT, AGAINST, UNCLEAR = why.SUPPORT, why.AGAINST, why.UNCLEAR


class LeadError(SystemExit):
    """輸入不對：停下來，不給數字。"""


# ---- 訓練清單 ----


def names():
    return {f"{g}-M-s{s}": (g, s) for g, row in TRAIN.items() for s in row[2]}


def train_line(name, group, seed, trial=False):
    _, trained_as, _, extra, _ = TRAIN[group]
    root = TRIAL if trial else RUNS / ROOT
    record = f"{rr_jobs.env()} scripts/student_lead.py inputs --name {name} --to {root}/inputs"
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_train",
        f"--group {trained_as} --size M --seed {seed} --schedule T",
        f"--shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--pack {mock.PACK} --out {root}/runs/{name}",
    ]
    if extra:
        parts.append(extra)
    parts.append("--select-scale percentile")
    if trial:
        parts.append("--smoke")
    return rr_jobs.line(name, f"{record} && {' '.join(parts)}")


def jobs(args):
    found = names()
    if args.smoke:  # 六種各試一次，都用那一種的第一個種子
        found = {f"{g}-M-s{row[2][0]}": (g, row[2][0]) for g, row in TRAIN.items()}
    print("\n".join(train_line(n, g, s, args.smoke) for n, (g, s) in found.items()))


def describe_inputs(name, base=RUNS, digest=retest.sha):
    """這一次訓練會讀的檔和 sha256。窗要跟做兩張表的知識包時記下的一樣。"""
    group, _ = names()[name]
    shared = base / rr_jobs.SHARED.relative_to(RUNS)
    pack = base / mock.PACK.relative_to(RUNS)
    paths = {"calibration": base / rr_jobs.CALIBRATION.relative_to(RUNS)}
    paths |= {f"shared/{f}": shared / f for f in tables_cli.SHARED_FILES}
    paths |= {f"pack/{f}": pack / f for f in TRAIN[group][4]}
    files = {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}
    known = base / tables_cli.PACKS.relative_to(RUNS) / "all/manifest.json"
    want = retest.read_json(known)["source_pack_sha256"]
    for f in ("windows.npz", "manifest.json"):
        if files[f"pack/{f}"]["sha256"] != want[f]:
            raise LeadError(f"停止：知識包的 {f} 跟 12/29 做兩張表的時候不一樣")
    return {"name": name, "group": group, "files": files}


def inputs(args):
    if args.name not in names():
        raise LeadError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    found = describe_inputs(args.name)
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if retest.read_json(path) != found:
            raise LeadError(f"停止：{path} 記下的檔跟現在的不一樣")
        print(f"{args.name}：輸入檔沒有變", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{args.name}：記下 {path}", flush=True)


# ---- 打分 ----


def all_runs():
    """{(名稱, 種子): 資料夾}，相對於 ``student-road/runs``。"""
    return {(g, s): f"{ROOT}/runs/{n}" for n, (g, s) in names().items()}


def expected(group):
    """訓練紀錄裡應該看到的設定（種子、顯示卡、提交編號另外檢查）。"""
    trained_as = TRAIN[group][1]
    fill = trained_as != "S1+dense-nofill"
    return {
        "group": trained_as,
        "size": "M",
        "feat": None,
        "schedule": "T",
        "steps": STEPS,
        "score_from_step": SCORE_FROM if fill else 1,
        "checkpoints": CHECKPOINTS if fill else CHECKPOINTS_NOFILL,
        "dense": True,  # 六種的分數頭都是每條訊息各出一個，S1+pool 也是
        "local_fill": fill,
        "pack_fill": False,
        "calibration_seed": CALIBRATION_SEED,
        "held_family": None,
        "shuffle_targets_seed": None,
        "select_scale": retest.SELECT_SCALE,
        "smoke": False,
        **SUBSETS.get(group, {}),
    }


def loss_terms(group):
    """最後一步應該有哪幾項損失。"""
    trained_as = TRAIN[group][1]
    score_term = "fm_score" if trained_as == "S1+pool" else "fm_score_msg"
    return {score_term} if trained_as == "S1+dense-nofill" else {"local_mlm", score_term}


def check_sources(base, config):
    """訓練紀錄裡的知識包和本地窗，要是登記的那一份。"""
    pack = base / mock.PACK.relative_to(RUNS)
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


def check_families(found, total):
    """每一類各幾窗：要有記錄、都是正整數，加起來等於留下來的攻擊窗。"""
    if not isinstance(found, dict) or not all(type(n) is int and n > 0 for n in found.values()):
        return [f"{FAMILIES}：{found}，應該是每一類的窗數"]
    if sum(found.values()) != total:
        return [f"{FAMILIES}：加起來是 {sum(found.values())}，應該是 {total}"]
    return []


def check_training(config, metrics, group):
    """存檔的步數和損失項，要跟這一組的排程一樣。"""
    steps, dev = config.get("checkpoints") or [], metrics["development"]
    bad = []
    if set(map(int, dev)) != set(steps):
        bad.append(f"development：有 {len(dev)} 個存檔的成績，跟 checkpoints 的步數不一樣")
    if metrics["selected_step"] not in steps:
        bad.append(f"selected_step：{metrics['selected_step']} 不在 checkpoints 裡")
    terms = set(metrics["loss"][-1]) - {"step"} if metrics.get("loss") else set()
    if terms != loss_terms(group):
        bad.append(f"loss：最後一筆是 {sorted(terms)}，應該是 {sorted(loss_terms(group))}")
    return bad


def check_model(base, run, group, seed, digest=retest.sha):
    """一個模型 → (第幾步, 三個檔的 sha256, 問題)。不印也不回傳成績。"""
    path = base / run
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, None, [f"沒有 {'、'.join(absent)}"]
    config, metrics = (
        retest.read_json(path / "config.json"),
        retest.read_json(path / "metrics.json"),
    )
    want = expected(group) | {"seed": seed}
    # 沒有記錄也要算錯：「沒有這個欄位」跟「記的是空的」不一樣
    bad = [
        f"{k}：{config.get(k, '沒有記錄')}，應該是 {v}"
        for k, v in want.items()
        if k not in config or config[k] != v
    ]
    bad += [
        f"{k}：{config[k]}，這一組不該有這個欄位"
        for k in SUBSET_FIELDS
        if k in config and k not in want and not (k == FAMILIES and group in FEWER)
    ]
    if group in FEWER:
        bad += check_families(config.get(FAMILIES), want["pack_attack_windows"])
    if config.get("exclude_dev_recordings", "沒有記錄") not in (None, []):
        bad.append(f"exclude_dev_recordings：{config.get('exclude_dev_recordings', '沒有記錄')}")
    if not COMMIT.fullmatch(str(config.get("commit"))):
        bad.append(f"提交編號不對：{config.get('commit')}")
    bad += check_sources(base, config)
    bad += check_training(config, metrics, group)
    if retest.GPU not in str(config.get("gpu")):
        bad.append(f"顯示卡是 {config.get('gpu')}")
    record = base / ROOT / "inputs" / f"{path.name}.json"
    if not record.is_file():
        bad.append("沒有訓練前記下的檔")
    elif retest.read_json(record) != describe_inputs(path.name, base, digest):
        bad.append("訓練前記下的檔跟現在的不一樣")
    dev = metrics["development"]
    if not dev:
        return None, None, bad
    step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k))
    if step != metrics["selected_step"] or not (path / f"step-{step}.pt").is_file():
        return None, None, [*bad, "選到的存檔不對，或檔案不見了"]
    files = {
        "config_sha256": path / "config.json",
        "metrics_sha256": path / "metrics.json",
        "checkpoint_sha256": path / f"step-{step}.pt",
    }
    return step, {k: digest(p) for k, p in files.items()}, bad


def plan_models(base, smoke=False):
    out, wrong = {}, []
    for (group, seed), run in all_runs().items():
        if smoke and not (base / run / "metrics.json").is_file():
            continue
        step, hashes, bad = check_model(base, run, group, seed)
        if bad:
            wrong.append(f"{run}：{'；'.join(bad)}")
        else:
            out[run] = {"group": group, "seed": seed, "step": step} | hashes
            if group in FEWER:  # 報告要列，那時候讀不到訓練紀錄
                out[run][FAMILIES] = retest.read_json(base / run / "config.json")[FAMILIES]
    if wrong:
        raise LeadError("停止：\n" + "\n".join(wrong))
    if not out:
        raise LeadError("停止：還沒有練好的模型")
    return dict(list(out.items())[:1]) if smoke else out


def score(args):
    lock_path = RUNS / retest.OLD_LOCK
    lock = retest.read_json(lock_path)
    models = plan_models(RUNS, args.smoke)

    import student_rerun_eval as rr  # 會匯入 torch

    rr.verify({**lock, "runs": []})
    windows, sets, vocab = retest.load_inputs(rr, rr_jobs.CALIBRATION, lock, smoke=True)
    meta = retest.read_json(rr.sft.META)
    found = mock.clean_index(rr.data.RoadWindows.load(), meta)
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
    retest.score_all(args.out, plan, windows, score_one)


# ---- 報告（只用 numpy） ----


def load_scores(folder):
    """{(名稱, 種子): 模擬考上的數字}，和模擬考的標籤。"""
    result = retest.read_json(folder / "result.json")
    saved = retest.read_json(folder / "scores.json")
    want = {run: key for key, run in all_runs().items()}
    if result["smoke"] or set(result["runs"]) != set(want):
        raise LeadError(f"停止：{folder} 不是 {len(want)} 個模型的正式打分")
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        labels = z["dev_label"]
        clean = {n: z[f"clean|{n}|index"] for n in mock.CLEAN}
    out = {}
    for run, key in want.items():
        path = folder / retest.score_file(run)
        if retest.sha(path) != saved[run]:
            raise LeadError(f"停止：{path} 跟打分時記下的不一樣")
        with np.load(path, allow_pickle=False) as z:
            out[key] = mock.metrics(mock.fused_scores(dict(z), clean), labels)
    return out, labels


def same_windows(folders):
    """每個分數資料夾的 ``windows.npz``：陣列的名稱、形狀、內容都要一樣，不一樣就停。"""
    first, *others = folders
    with np.load(first / "windows.npz", allow_pickle=False) as z:
        want = dict(z)
    for folder in others:
        with np.load(folder / "windows.npz", allow_pickle=False) as z:
            found = dict(z)
        where = f"停止：{folder} 跟 {first} 打分的窗不一樣"
        if set(found) != set(want):
            raise LeadError(f"{where}，只有一邊有 {'、'.join(sorted(set(found) ^ set(want)))}")
        for name, x in want.items():
            if found[name].shape != x.shape:
                raise LeadError(f"{where}，{name} 的形狀是 {found[name].shape} 和 {x.shape}")
            if not np.array_equal(found[name], x):
                raise LeadError(f"{where}，{name} 的內容不同")


def attack_families(runs):
    """攻擊變少的兩組，每一類各留了幾窗。5 個種子抽的是同一批窗，數字要一樣。"""
    out = {}
    for group in FEWER:
        found = [runs[run].get(FAMILIES) for (g, _), run in all_runs().items() if g == group]
        bad = check_families(found[0], SUBSETS[group]["pack_attack_windows"])
        if bad:
            raise LeadError(f"停止：{group} 的 {bad[0]}")
        if any(x != found[0] for x in found):
            raise LeadError(f"停止：{group} 各個種子的 {FAMILIES} 不一樣")
        out[group] = found[0]
    return out


def need_seeds(models, seeds, what):
    if sorted(models) != sorted(seeds):
        raise LeadError(f"停止：{what} 的種子是 {sorted(models)}，應該是 {sorted(seeds)}")


def join(old, new, what):
    """兩批種子合成 10 次；有重複、或不是種子 0～9 就停。"""
    if set(old) & set(new):
        raise LeadError(f"停止：{what} 兩批的種子重複了，{sorted(set(old) & set(new))}")
    need_seeds(old | new, TEN, what)
    return {s: (old | new)[s] for s in TEN}


def answers_verdict(pool, dense):
    """實驗一：10 次對 10 次。誤報差＝pool − dense，偵測差＝dense − pool（百分點）。"""
    need_seeds(pool, TEN, "S1+pool")
    need_seeds(dense, TEN, "S1+dense")
    fpr = why.interval(why.paired(pool, dense, "fpr_own", 100.0))
    tpr = why.interval(why.paired(dense, pool, "tpr10_own", 100.0))
    if fpr["low"] > G.TOL or tpr["low"] > G.TOL:
        verdict, words = SUPPORT, "只給整窗一個答案，亂報比較多或偵測比較差：128 個答案有用"
    elif fpr["mean"] <= G.TOL and tpr["mean"] <= G.TOL:
        verdict, words = (
            AGAINST,
            "只給整窗一個答案，亂報沒有比較多、偵測也沒有比較差：頭的形狀就夠了",
        )
    else:
        verdict, words = UNCLEAR, "有差，但區間包含 0"
    out = {"verdict": verdict, "words": words, "false_alarms": why.false_alarms(pool)}
    return out | {"fpr_pp_pool_minus_dense": fpr, "tpr_pp_dense_minus_pool": tpr}


def matched_verdict(matched):
    """實驗二：隨機抽的知識包，3 次平均的攻擊開始前誤報。"""
    need_seeds(matched, THREE, "S1+dense-matched")
    rate = why.mean(matched, "fpr_own")
    if rate <= MATCHED_LOW + G.TOL:
        verdict, words = SUPPORT, "同一份知識包，舊教法亂報、新教法不亂報"
    elif rate >= MATCHED_HIGH - G.TOL:
        verdict, words = AGAINST, "新教法在這份知識包上也亂報"
    else:
        verdict, words = UNCLEAR, "介於兩者之間"
    return {"verdict": verdict, "words": words, "fpr_own": rate}


def attack_verdict(original, fewer):
    """實驗三：掉多少＝原本（17.6%）− 攻擊變少的那一版，同種子相減。"""
    need_seeds(original, FIRST, "2.3-19 的 S1+dense")
    need_seeds(fewer, FIRST, "攻擊變少的那一版")
    diffs = {k: why.interval(why.paired(original, fewer, k)) for k in why.KEYS}
    tpr, auroc = diffs["tpr10_own"]["mean"], diffs["auroc10"]["mean"]
    if tpr < SMALL_TPR - G.TOL and auroc < SMALL_AUROC - G.TOL:
        verdict, words = SUPPORT, "攻擊變少也教得會"
    elif tpr >= LARGE_TPR - G.TOL or auroc >= LARGE_AUROC - G.TOL:
        verdict, words = AGAINST, "攻擊變少就教不會"
    else:
        verdict, words = UNCLEAR, "有變差，但沒有差到算教不會"
    out = {"verdict": verdict, "words": words, "false_alarms": why.false_alarms(fewer)}
    return out | {"original_minus_fewer": diffs}


def fill_verdict(with_fill, without):
    """實驗四：跟 2.3-20 的戊同一條規則。"""
    need_seeds(with_fill, FIRST, "2.3-19 的 S1+dense")
    need_seeds(without, FIRST, "S1+dense-nofill")
    return why.fill_verdict(with_fill, without)


def pick(scores, group):
    return {s: m for (name, s), m in scores.items() if name == group}


def summarize(lead, before, base):
    """``lead``：這次的、``before``：2.3-20 的 {(名稱, 種子): 數字}。

    ``base``：2.3-19 的 {組別: {種子: 數字}}。回傳（要列出來的每一組, 判定）。
    """
    new = {g: pick(lead, g) for g in TRAIN}
    dense, again = base["S1+dense"], pick(before, "S1+dense")
    groups = new | {
        "S1+pool": join(pick(before, "S1+pool"), new["S1+pool"], "S1+pool"),
        "S1+dense（種子 0～4）": dense,
        "S1+dense（種子 5～9）": again,
        "S1+dense（種子 0～9）": join(dense, again, "S1+dense"),
        "S1+score-unseen": pick(before, "S1+score-unseen"),
        "S1+score-matched": pick(before, "S1+score-matched"),
    }
    verdicts = {
        "實驗一": answers_verdict(groups["S1+pool"], groups["S1+dense（種子 0～9）"]),
        "實驗二": matched_verdict(new["S1+dense-matched"]),
        "實驗三，攻擊佔 5%": attack_verdict(dense, new["S1+dense-attack5"]),
        "實驗三，攻擊佔 1%": attack_verdict(dense, new["S1+dense-attack1"]),
        "實驗四": fill_verdict(dense, new["S1+dense-nofill"]),
    }
    return groups, verdicts


def readme(groups, verdicts, families):
    head = ["教法（平均）", "次數", "攻擊開始前誤報", "偵測率", "誤報 1% 時的偵測率", "AUROC"]
    lines = ["# 主版本改成「只教分數」：四組補做的實驗（2.3-21）", ""]
    lines += ["只在模擬考上算成績，考卷的窗沒有拿來打分。規則在 2.3-21 的登記。", ""]
    lines += ["這裡的結果不改 2.2-28 的四關，也不自動改任何標準。", ""]
    lines += [f"- {k}：**{v['verdict']}**。{v['words']}" for k, v in verdicts.items()] + [""]
    known = {
        "S1+dense（種子 0～4）": "2.3-19：新教法，種子 0～4（`S1+dense`）",
        "S1+dense（種子 5～9）": "2.3-20：新教法，種子 5～9（`S1+dense`）",
        "S1+dense（種子 0～9）": "上面兩批合起來（`S1+dense`）",
        "S1+score-unseen": f"2.3-20 的{why.TRAIN['S1+score-unseen'][0]}（`S1+score-unseen`）",
        "S1+score-matched": f"2.3-20 的{why.TRAIN['S1+score-matched'][0]}（`S1+score-matched`）",
    }
    titles = {g: f"{row[0]}（`{g}`）" for g, row in TRAIN.items()} | known
    lines += mock.table(head, [why.row(titles[g], m) for g, m in groups.items()], right=1)
    lines += ["`S1+pool` 的 10 次是 2.3-20 的種子 0～2 加這次的種子 3～9。", ""]
    lines += ["誤報窗數加起來（上限照訓練的次數放大；實驗一、三只列，不拿來判定）：", ""]
    files = list(mock.CLEAN)
    rows = []
    for name, x in ((k, v["false_alarms"]) for k, v in verdicts.items() if "false_alarms" in v):
        cells = [f"{x['files'][n]}／{x['file_limits'][n]}" for n in files]
        rows.append([name, *cells, f"{x['total']}／{x['limit']}", "過" if x["ok"] else "沒過"])
    lines += mock.table(["實驗", *files, "合計／上限", "有沒有超過"], rows, right=1)
    lines += ["配對差的平均和區間（同種子相減）：", ""]
    names_ = dict(zip(why.KEYS, head[2:], strict=True))
    one, rows = verdicts["實驗一"], []
    for name, d in (
        ("只給整窗一個 − 每條訊息各一個，誤報", one["fpr_pp_pool_minus_dense"]),
        ("每條訊息各一個 − 只給整窗一個，偵測率", one["tpr_pp_dense_minus_pool"]),
    ):
        cells = [f"{d[x]:+.2f}" for x in ("mean", "low", "high")]
        rows.append([f"實驗一：{name}（百分點，10 次）", *cells])
    for key, what, field in (
        ("實驗三，攻擊佔 5%", "原本 − 攻擊佔 5%", "original_minus_fewer"),
        ("實驗三，攻擊佔 1%", "原本 − 攻擊佔 1%", "original_minus_fewer"),
        ("實驗四", "有填空 − 沒填空", "with_minus_without"),
    ):
        for k, d in verdicts[key][field].items():
            cells = [f"{d[x]:+.4f}" for x in ("mean", "low", "high")]
            rows.append([f"{key[:3]}：{what}，{names_[k]}", *cells])
    lines += mock.table(["比較", "平均", "下限", "上限"], rows, right=1)
    lines += ["實驗三的知識包，每一類攻擊各留了幾窗（注入和偽裝合在一起算）：", ""]
    kinds = sorted({k for x in families.values() for k in x})
    rows = [[k, *(x.get(k, 0) for x in families.values())] for k in kinds]
    rows.append(["合計", *(sum(x.values()) for x in families.values())])
    lines += mock.table(["攻擊", *(f"`{g}`" for g in families)], rows, right=1)
    return "\n".join(lines)


def report(args):
    if args.out.exists():
        raise LeadError(f"停止：{args.out} 已經存在，不覆蓋")
    scores, labels = mock.load_scores(args.base)
    base = mock.by_group(scores, labels)
    before, _ = why.load_scores(args.why)
    lead, _ = load_scores(args.scores)
    same_windows([args.base, args.why, args.scores])
    families = attack_families(retest.read_json(args.scores / "result.json")["runs"])
    groups, verdicts = summarize(lead, before, base)
    args.out.mkdir(parents=True)
    result = {"verdicts": verdicts, "models": groups, FAMILIES: families}
    result["script_sha256"] = retest.sha(__file__)
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    (args.out / "result.json").write_text(text + "\n", encoding="utf-8")
    words = readme(groups, verdicts, families)
    (args.out / "README.md").write_text(words, encoding="utf-8")
    print(words)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    j = ops.add_parser("jobs")
    j.add_argument("--smoke", action="store_true", help="六種訓練各試跑 4 步")
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True)
    i.add_argument("--to", type=Path, default=RUNS / ROOT / "inputs")
    s = ops.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--smoke", action="store_true", help="只替一個已經練好的模型打分")
    r = ops.add_parser("report")
    r.add_argument("--scores", type=Path, required=True, help="這次 28 個模型的分數")
    r.add_argument("--why", type=Path, required=True, help="2.3-20 的分數")
    r.add_argument("--base", type=Path, required=True, help="2.3-19 挑出來的存檔的分數")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"jobs": jobs, "inputs": inputs, "score": score, "report": report}[args.op](args)


if __name__ == "__main__":
    main()
