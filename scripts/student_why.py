"""為什麼這樣教（2.3-20）：五組解釋用的實驗。只用模擬考的窗，不讀、不算任何一個考卷的窗。

    PYTHONPATH=src:scripts python scripts/student_why.py jobs [--smoke]      # 27 次訓練
    PYTHONPATH=src:scripts python scripts/student_why.py inputs --name <模型>  # 訓練前記檔
    PYTHONPATH=src:scripts python scripts/student_why.py score --out <分數>    # 要顯示卡
    PYTHONPATH=src:scripts python scripts/student_why.py report --scores <分數> \\
        --base <2.3-19 的分數> --out <結果>

規則寫在 docs/steps/2.3-20-student-why.md，訓練以前就提交。這裡的結果只用來解釋，
不改 2.3-19 已經照規則選出來的教法。

- 甲 ``S1+pool``：分數頭跟「每條訊息各一個」一樣，但只給整窗一個答案。
- 乙 ``S1+score-unseen``／``S1+score-matched``：舊教法，知識包只留老師模型沒練過的窗；
  對照是一樣大小、隨機抽的知識包。
- 丙 ``main-dense-shuffled``：新教法，分數和特徵換到別的窗上。
- 丁 ``S1+dense``、``main-dense``：各換 5 個新的種子（5～9）再練一次。
- 戊 ``main-dense-nofill``：新教法，完全不練填空，總步數一樣。

``score`` 的輸出格式跟 ``student_mock_exam.py`` 一樣。``report`` 只用 numpy。
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli

from canfl.student import gates as G

RUNS = rr_jobs.RUNS
ROOT = "student-why-20261230"
TRIAL = rr_jobs.HOME / "data/can-fl/demo-runs/student-why-smoke-20261230"
FIRST, THREE, SECOND = (0, 1, 2, 3, 4), (0, 1, 2), (5, 6, 7, 8, 9)
SCORE = ("manifest.json", "windows.npz", "fm_scores.npz")
MSG = ("manifest.json", "windows.npz", "fm_msg_nll.npz")
FEAT = (*MSG, "fm_feat_msg32.npz")
SHUFFLE = mock.SHUFFLE_SEED

# 名稱: (白話, 訓練程式的組別, 種子, 額外的參數, 會讀的知識包檔)
TRAIN = {
    "S1+pool": ("甲：分數頭一樣，只給整窗一個答案", "S1+pool", THREE, "", SCORE),
    "S1+score-unseen": (
        "乙：舊教法，知識包只留老師模型沒練過的窗",
        "S1+score",
        THREE,
        "--pack-subset unseen",
        SCORE,
    ),
    "S1+score-matched": (
        "乙的對照：舊教法，一樣大小、隨機抽的知識包",
        "S1+score",
        THREE,
        "--pack-subset matched",
        SCORE,
    ),
    "main-dense-shuffled": (
        "丙：新教法，分數和特徵打亂",
        "main-dense",
        THREE,
        f"--feat msg32 --shuffle-targets {SHUFFLE}",
        FEAT,
    ),
    "S1+dense": ("丁：只教分數，每條訊息各一個（新種子）", "S1+dense", SECOND, "", MSG),
    "main-dense": (
        "丁：分數加特徵，每條訊息各一個（新種子）",
        "main-dense",
        SECOND,
        "--feat msg32",
        FEAT,
    ),
    "main-dense-nofill": (
        "戊：新教法，不練填空",
        "main-dense-nofill",
        FIRST,
        "--feat msg32",
        FEAT,
    ),
}
OLD = "score-only"  # 12/19 練的：只教分數、每窗一個、不練填空（2.3-17）。只列
OLD_NAME = "只教分數、每窗一個、不練填空（12/19 練的，只列）"
T975 = {3: 4.303, 5: 2.776, 10: 2.262}
# 判定用的數字，登記在 2.3-20
POOL_LOW, POOL_HIGH = 0.05, 0.15  # 甲：誤報率平均
SUBSET_RATIO = 0.5  # 乙：只留沒練過的窗，誤報要降到對照的一半以下
SHUFFLE_AUROC, SHUFFLE_TPR = 0.05, 0.20  # 丙：打亂以後至少要掉這麼多
SUPPORT, AGAINST, UNCLEAR = "支持", "不支持", "分不出來"


class WhyError(SystemExit):
    """輸入不對：停下來，不給數字。"""


# ---- 訓練清單 ----


def names():
    return {f"{g}-M-s{s}": (g, s) for g, row in TRAIN.items() for s in row[2]}


def train_line(name, group, seed, trial=False):
    _, trained_as, _, extra, _ = TRAIN[group]
    root = TRIAL if trial else RUNS / ROOT
    record = f"{rr_jobs.env()} scripts/student_why.py inputs --name {name} --to {root}/inputs"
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
    if args.smoke:  # 新寫的三種各試一次
        keep = ("S1+pool-M-s0", "S1+score-unseen-M-s0", "S1+score-matched-M-s0")
        found = {n: found[n] for n in (*keep, "main-dense-nofill-M-s0")}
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
            raise WhyError(f"停止：知識包的 {f} 跟 12/29 做兩張表的時候不一樣")
    return {"name": name, "group": group, "files": files}


def inputs(args):
    if args.name not in names():
        raise WhyError(f"停止：{args.name} 不是登記的 {len(names())} 個模型")
    found = describe_inputs(args.name)
    tables_cli.check_calibration(found["files"]["calibration"]["sha256"])
    path = args.to / f"{args.name}.json"
    if path.exists():
        if retest.read_json(path) != found:
            raise WhyError(f"停止：{path} 記下的檔跟現在的不一樣")
        print(f"{args.name}：輸入檔沒有變", flush=True)
        return
    args.to.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, found)
    print(f"{args.name}：記下 {path}", flush=True)


# ---- 打分 ----


def all_runs():
    """{(名稱, 種子): 資料夾}，相對於 ``student-road/runs``。"""
    out = {(g, s): f"{ROOT}/runs/{n}" for n, (g, s) in names().items()}
    return out | {(OLD, s): f"{mock.SEEN}/s-score-only-s{s}" for s in THREE}


def expected(group):
    """訓練紀錄裡應該看到的設定。"""
    if group == OLD:
        return {"group": OLD, "feat": None}
    _, trained_as, _, extra, _ = TRAIN[group]
    words = extra.split()

    def value(flag):
        return words[words.index(flag) + 1] if flag in words else None

    shuffle = value("--shuffle-targets")
    return {
        "group": trained_as,
        "feat": value("--feat"),
        "pack_subset": value("--pack-subset"),
        "shuffle_targets_seed": int(shuffle) if shuffle else None,
        "select_scale": retest.SELECT_SCALE,
    }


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
    want = expected(group) | {"size": "M", "seed": seed, "held_family": None, "smoke": False}
    bad = [f"{k}：{config.get(k)}，應該是 {v}" for k, v in want.items() if config.get(k) != v]
    if len(str(config.get("commit"))) != 40:
        bad.append("沒有記錄程式的提交編號")
    if group != OLD:
        if retest.GPU not in str(config.get("gpu")):
            bad.append(f"顯示卡是 {config.get('gpu')}")
        record = base / ROOT / "inputs" / f"{path.name}.json"
        if not record.is_file():
            bad.append("沒有訓練前記下的檔")
        elif retest.read_json(record) != describe_inputs(path.name, base, digest):
            bad.append("訓練前記下的檔跟現在的不一樣")
    dev = metrics["development"]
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
        if smoke and (group != OLD or not (base / run / "metrics.json").is_file()):
            continue
        step, hashes, bad = check_model(base, run, group, seed)
        if bad:
            wrong.append(f"{run}：{'；'.join(bad)}")
        else:
            out[run] = {"group": group, "seed": seed, "step": step} | hashes
    if wrong:
        raise WhyError("停止：\n" + "\n".join(wrong))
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

KEYS = ("fpr_own", "tpr10_own", "tpr10_at_fpr1", "auroc10")


def load_scores(folder):
    """{(名稱, 種子): 模擬考上的數字}，和模擬考的標籤。"""
    result = retest.read_json(folder / "result.json")
    saved = retest.read_json(folder / "scores.json")
    want = {run: key for key, run in all_runs().items()}
    if result["smoke"] or set(result["runs"]) != set(want):
        raise WhyError(f"停止：{folder} 不是 {len(want)} 個模型的正式打分")
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        labels = z["dev_label"]
        clean = {n: z[f"clean|{n}|index"] for n in mock.CLEAN}
    out = {}
    for run, key in want.items():
        path = folder / retest.score_file(run)
        if retest.sha(path) != saved[run]:
            raise WhyError(f"停止：{path} 跟打分時記下的不一樣")
        with np.load(path, allow_pickle=False) as z:
            out[key] = mock.metrics(mock.fused_scores(dict(z), clean), labels)
    return out, labels


def mean(models, key):
    return float(np.mean([m[key] for m in models.values()]))


def interval(diffs):
    """配對差的平均和區間（3、5 或 10 個）。"""
    d = G.finite(diffs, "配對差").astype(np.float64)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    half = T975[len(d)] * sd / math.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "sd": sd, "low": m - half, "high": m + half}


def paired(a, b, key, factor=1.0):
    if set(a) != set(b):
        raise WhyError(f"停止：兩邊的種子不一樣，{sorted(a)} 和 {sorted(b)}")
    return [factor * (a[s][key] - b[s][key]) for s in sorted(a)]


def false_alarms(models):
    """誤報窗數加起來，跟 2.3-19 第三關甲同一條規則；上限照訓練的次數放大。"""
    times = len(models) / len(G.SEEDS)
    sums = {n: sum(m["alarms"][n] for m in models.values()) for n in mock.CLEAN}
    limits = {n: int(mock.FILE_LIMITS[n] * times) for n in mock.CLEAN}
    total = sum(sums.values())
    limit = int(mock.CLEAN_TOTAL * len(models) * mock.TOTAL_PERCENT / 100 + 1e-9)
    ok = total <= limit and all(sums[n] <= limits[n] for n in mock.CLEAN)
    return {"ok": ok, "total": total, "limit": limit, "files": sums, "file_limits": limits}


def pool_verdict(pool):
    rate = mean(pool, "fpr_own")
    if rate <= POOL_LOW + G.TOL:
        verdict, words = AGAINST, "只給整窗一個答案也不亂報：好處來自頭的形狀，不是 128 個答案"
    elif rate >= POOL_HIGH - G.TOL:
        verdict, words = SUPPORT, "只給整窗一個答案就亂報：好處來自 128 個答案"
    else:
        verdict, words = UNCLEAR, "介於兩者之間"
    return {"verdict": verdict, "words": words, "fpr_own": rate}


def subset_verdict(unseen, matched):
    diffs = paired(unseen, matched, "fpr_own")
    a, b = mean(unseen, "fpr_own"), mean(matched, "fpr_own")
    if max(diffs) < 0 and a <= SUBSET_RATIO * b + G.TOL:
        verdict = SUPPORT
        words = "拿掉老師模型練過的窗，亂報就少一半以上：舊教法是在學「老師模型有沒有練過」"
    elif a >= b:
        verdict, words = AGAINST, "拿掉老師模型練過的窗，亂報沒有變少"
    else:
        verdict, words = UNCLEAR, "有變少，但不到一半，或不是每一次都變少"
    return {"verdict": verdict, "words": words, "unseen": a, "matched": b, "diffs": diffs}


def shuffle_verdict(real, shuffled):
    auroc = mean(real, "auroc10") - mean(shuffled, "auroc10")
    tpr = mean(real, "tpr10_own") - mean(shuffled, "tpr10_own")
    ok = auroc >= SHUFFLE_AUROC - G.TOL and tpr >= SHUFFLE_TPR - G.TOL
    words = "打亂以後學不會：學到的是老師模型的分數" if ok else "打亂以後沒有差很多"
    return {"verdict": SUPPORT if ok else AGAINST, "words": words, "auroc10": auroc, "tpr": tpr}


def seeds_verdict(score_only, with_feat, old_score_only, old_with_feat):
    """丁：只教分數那一版，換 5 個新種子，誤報窗數過不過 2.3-19 的上限。"""
    new = {"S1+dense": false_alarms(score_only), "main-dense": false_alarms(with_feat)}
    both_a, both_b = score_only | old_score_only, with_feat | old_with_feat
    if len(both_a) != 10 or len(both_b) != 10:
        raise WhyError("停止：新舊種子重複了")
    ten = {"S1+dense": false_alarms(both_a), "main-dense": false_alarms(both_b)}
    diff = interval(paired(both_a, both_b, "fpr_own", 100.0))
    if not new["S1+dense"]["ok"]:
        verdict, words = SUPPORT, "新的 5 次還是超過上限：只教分數不夠"
    else:
        verdict, words = UNCLEAR, "新的 5 次過了：只能說分不出來，加特徵比較保險"
    out = {"verdict": verdict, "words": words, "new": new, "ten": ten}
    return out | {"fpr_pp_score_only_minus_with_feat": diff}


def fill_verdict(with_fill, without):
    alarms = false_alarms(without)
    diffs = {k: interval(paired(with_fill, without, k)) for k in KEYS}
    better = diffs["auroc10"]["low"] > G.TOL or diffs["tpr10_at_fpr1"]["low"] > G.TOL
    if not alarms["ok"] or better:
        verdict, words = SUPPORT, "不練填空，誤報超過上限或偵測變差：填空有用"
    else:
        verdict, words = AGAINST, "不練填空也過誤報上限，偵測也沒有比較差：看不出填空有用"
    return {"verdict": verdict, "words": words, "false_alarms": alarms, "with_minus_without": diffs}


def summarize(why, base):
    """``why``：這次的 {(名稱, 種子): 數字}。``base``：2.3-19 的 {組別: {種子: 數字}}。"""
    groups = {g: {s: m for (name, s), m in why.items() if name == g} for g in (*TRAIN, OLD)}
    first3 = {s: base["main-dense"][s] for s in THREE}  # 丙也只練了種子 0～2
    verdicts = {
        "甲": pool_verdict(groups["S1+pool"]),
        "乙": subset_verdict(groups["S1+score-unseen"], groups["S1+score-matched"]),
        "丙": shuffle_verdict(first3, groups["main-dense-shuffled"]),
        "丁": seeds_verdict(
            groups["S1+dense"], groups["main-dense"], base["S1+dense"], base["main-dense"]
        ),
        "戊": fill_verdict(base["main-dense"], groups["main-dense-nofill"]),
    }
    return groups, verdicts


def row(name, models):
    cells = [mock.pct(mean(models, k)) for k in KEYS[:3]]
    return [name, len(models), *cells, f"{mean(models, 'auroc10'):.4f}"]


def readme(groups, verdicts, base):
    head = ["教法（平均）", "次數", "攻擊開始前誤報", "偵測率", "誤報 1% 時的偵測率", "AUROC"]
    lines = ["# 為什麼這樣教（2.3-20）", ""]
    lines += ["只用模擬考的窗，沒有碰考卷。規則在 2.3-20 的登記。這裡的結果不改選好的教法。", ""]
    lines += [f"- {k}：**{v['verdict']}**。{v['words']}" for k, v in verdicts.items()] + [""]
    rows = [row(f"{TRAIN[g][0]}（`{g}`）", groups[g]) for g in TRAIN]
    rows.append(row(OLD_NAME, groups[OLD]))
    rows += [row(f"2.3-19：{mock.NAMES[g]}", m) for g, m in base.items()]
    lines += mock.table(head, rows, right=1)
    lines += ["誤報窗數加起來（上限照訓練的次數放大）：", ""]
    files = list(mock.CLEAN)
    found = {
        "丁：只教分數，新的 5 次": verdicts["丁"]["new"]["S1+dense"],
        "丁：分數加特徵，新的 5 次": verdicts["丁"]["new"]["main-dense"],
        "丁：只教分數，10 次": verdicts["丁"]["ten"]["S1+dense"],
        "丁：分數加特徵，10 次": verdicts["丁"]["ten"]["main-dense"],
        "戊：不練填空，5 次": verdicts["戊"]["false_alarms"],
    }
    rows = []
    for name, x in found.items():
        cells = [f"{x['files'][n]}／{x['file_limits'][n]}" for n in files]
        rows.append([name, *cells, f"{x['total']}／{x['limit']}", "過" if x["ok"] else "沒過"])
    lines += mock.table(["教法", *files, "合計／上限", "判定"], rows, right=1)
    lines += ["配對差的平均和區間：", ""]
    names_ = dict(zip(KEYS, head[2:], strict=True))
    rows = [
        [f"戊：有填空 − 沒填空，{names_[k]}", *(f"{d[x]:+.4f}" for x in ("mean", "low", "high"))]
        for k, d in verdicts["戊"]["with_minus_without"].items()
    ]
    d = verdicts["丁"]["fpr_pp_score_only_minus_with_feat"]
    cells = [f"{d[x]:+.2f}" for x in ("mean", "low", "high")]
    rows.append(["丁：只教分數 − 分數加特徵，誤報（百分點，10 次）", *cells])
    lines += mock.table(["比較", "平均", "下限", "上限"], rows, right=1)
    return "\n".join(lines)


def report(args):
    if args.out.exists():
        raise WhyError(f"停止：{args.out} 已經存在，不覆蓋")
    scores, labels = mock.load_scores(args.base)
    base = mock.by_group(scores, labels)
    why, same = load_scores(args.scores)
    if not np.array_equal(same, labels):
        raise WhyError("停止：兩次打分的窗不一樣")
    groups, verdicts = summarize(why, base)
    args.out.mkdir(parents=True)
    result = {"verdicts": verdicts, "models": groups, "base": base}
    result["script_sha256"] = retest.sha(__file__)
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    (args.out / "result.json").write_text(text + "\n", encoding="utf-8")
    words = readme(groups, verdicts, base)
    (args.out / "README.md").write_text(words, encoding="utf-8")
    print(words)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    j = ops.add_parser("jobs")
    j.add_argument("--smoke", action="store_true", help="新寫的幾種訓練各試跑 4 步")
    i = ops.add_parser("inputs")
    i.add_argument("--name", required=True)
    i.add_argument("--to", type=Path, default=RUNS / ROOT / "inputs")
    s = ops.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--smoke", action="store_true", help="只替一個已經有的模型打分")
    r = ops.add_parser("report")
    r.add_argument("--scores", type=Path, required=True)
    r.add_argument("--base", type=Path, required=True, help="2.3-19 挑出來的存檔的分數")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"jobs": jobs, "inputs": inputs, "score": score, "report": report}[args.op](args)


if __name__ == "__main__":
    main()
