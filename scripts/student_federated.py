"""2.3-25：聯邦式學習的工作清單、打分和報表。只用模擬考，不讀任何一個考卷的窗。

    PYTHONPATH=src:scripts python scripts/student_federated.py jobs [--smoke]        # 15 次訓練
    PYTHONPATH=src:scripts python scripts/student_federated.py score --out <分數>     # 要顯示卡
    PYTHONPATH=src:scripts python scripts/student_federated.py report --scores <分數> \\
        --central <集中練最後一步的分數> --out <結果>

三組（種子 0～4）：B 每台車自己練、有知識包；C 聯邦、沒有知識包；D 聯邦、有知識包。
不挑存檔，一律用最後一輪。每一台車用自己路況的校準窗對齊分數（A 半）、定門檻（B 半），
成績是 5 台車等權平均。三個問題和界線寫在 docs/steps/2.3-25-student-federated.md，
這裡的 ``judge`` 照抄。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest

from canfl.student import gates as G

RUNS = rr_jobs.RUNS
ROOT = "student-federated-20270101"
CAR_MAP = "scripts/student_fm_cars.json"
PACK = RUNS / "student-fm-guided-20261129/K/all"
GROUPS, SEEDS = ("B", "C", "D"), G.SEEDS
CENTRAL, CENTRAL_STEP = "S1+dense", 12605  # 集中練的最後一步
CAR_NAMES = tuple(json.loads(Path(CAR_MAP).read_text("utf-8"))) if Path(CAR_MAP).is_file() else ()
AUROC_MARGIN = -0.01  # 第二題的護欄、第三題：AUROC 最多少 0.01
KEYS = ("auroc10", "tpr10_at_fpr1", "tpr10_own", "fpr_own", "fpr_home", "fpr_other")


class FedError(SystemExit):
    """輸入不對：停下來，不給數字。"""


# ---- 工作清單 ----


def names():
    return {f"{g}-s{s}": (g, s) for s in SEEDS for g in GROUPS}


def train_line(name, trial=False):
    group, seed = names()[name]
    root = RUNS / f"{ROOT}-smoke" if trial else RUNS / ROOT
    parts = [
        f"{rr_jobs.env()} -m canfl.student.fm_fed --group {group} --seed {seed}",
        f"--cars {CAR_MAP} --shared {rr_jobs.SHARED} --calibration {rr_jobs.CALIBRATION}",
        f"--pack {PACK} --out {root}/runs/{name}",
    ]
    return rr_jobs.line(name, " ".join(parts + ["--smoke"] * trial))


def jobs(args):
    chosen = [f"{g}-s0" for g in GROUPS] if args.smoke else names()
    print("\n".join(train_line(n, args.smoke) for n in chosen))


# ---- 打分 ----


def owners(fm_train, fm_fed, context, vocab, local_file, calibration, dev_uid):
    """{"cal_a_car", "cal_b_car", "dev_car"}：每一窗是哪一台車的路況，用跟本地窗同一個切點。"""
    car_map = json.loads(Path(CAR_MAP).read_text("utf-8"))
    with np.load(local_file, allow_pickle=False) as z:
        points = fm_fed.split_points(context, z["window_uid"], car_map)
    _, raw = fm_train.load_windows(calibration, vocab, ("label", "recording_group"))
    halves = fm_train.calibration_halves(len(raw["window_uid"]))
    uids = {"cal_a": raw["window_uid"][halves[0]], "cal_b": raw["window_uid"][halves[1]]}
    uids["dev"] = dev_uid
    return {f"{k}_car": fm_fed.car_of(context, v, car_map, points) for k, v in uids.items()}


def weight_files(name, cars):
    return [f"{c}.pt" for c in cars] if names()[name][0] == "B" else ["global.pt"]


def plan_models(base, cars, smoke=False):
    """{名稱|權重檔: 是誰、sha256}。少一個檔就停。"""
    out, commits = {}, set()
    for name, (group, seed) in names().items():
        folder = base / name
        if smoke and seed != 0:  # 試跑只有種子 0，三組都要在
            continue
        if not (folder / "metrics.json").is_file():
            raise FedError(f"停止：{folder} 沒有練完")
        config = retest.read_json(folder / "config.json")
        commits.add(config["commit"])
        if (config["group"], config["seed"]) != (group, seed) or config["smoke"] != smoke:
            raise FedError(f"停止：{folder} 的設定不是 {name}")
        if tuple(config["cars"]) != tuple(cars):
            raise FedError(f"停止：{folder} 的車跟這次不一樣")
        for file in weight_files(name, cars):
            digest = retest.sha(folder / file)
            out[f"{name}|{file[:-3]}"] = {"run": name, "file": file, "sha256": digest}
    if len(commits) != 1:
        raise FedError(f"停止：不是同一版程式練的，{sorted(commits)}")
    return out


def score(args):
    base = RUNS / (f"{ROOT}-smoke" if args.smoke else ROOT) / "runs"
    models = plan_models(base, CAR_NAMES, args.smoke)

    import student_rerun_eval as rr  # 會匯入 torch

    from canfl.student import fm_fed

    lock_path = RUNS / retest.OLD_LOCK
    lock = retest.read_json(lock_path)
    rr.verify({**lock, "runs": []})
    windows, sets, vocab = retest.load_inputs(rr, rr_jobs.CALIBRATION, lock, smoke=True)
    context = rr.data.RoadWindows.load()
    found = mock.clean_index(context, retest.read_json(rr.sft.META))
    windows, sets = mock.keep_only_mock(windows, sets, found)

    files = (rr_jobs.SHARED / "local.npz", rr_jobs.CALIBRATION)
    windows |= owners(rr.fm_train, fm_fed, context, vocab, *files, windows["dev_uid"])
    check_owners(windows)

    device = rr.torch.device("cuda")
    width, layers = rr.fm_train.SIZES["M"]

    def score_one(_, info):
        model = rr.fm_train.FMStudent(len(vocab), width=width, layers=layers, dense=True)
        path = base / info["run"] / info["file"]
        model.load_state_dict(rr.torch.load(path, weights_only=True))
        model.to(device)
        head, saved = names()[info["run"]][0] != "C", {}
        for part, x in sets.items():
            values = rr.fm_train.score_windows(model, x, device, head)
            saved |= {f"{part}|{c}": v for c, v in values.items()}
        return saved

    plan = {"smoke": args.smoke, "runs": models, "script_sha256": retest.sha(__file__)}
    retest.score_all(args.out, plan, windows, score_one)


# ---- 報表（只用 numpy） ----


def check_owners(windows):
    """每一個正常窗都要有車，不然「別台車的路況」會混進沒有人的窗。"""
    normal = windows["dev_label"] == 0
    for key, keep in (("cal_a", slice(None)), ("cal_b", slice(None)), ("dev", normal)):
        if not np.isin(windows[f"{key}_car"][keep], CAR_NAMES).all():
            raise FedError(f"停止：{key} 有正常窗不屬於任何一台車")


def car_metrics(z, windows, car):
    """一台車的成績：權重的分數 ``z``，配上這台車自己路況的校準窗。"""
    comps = [c for c in ("fill", "head") if f"cal_a|{c}" in z]
    mine = {k: windows[f"{k}_car"] == car for k in ("cal_a", "cal_b")}
    if min(m.sum() for m in mine.values()) < 100:
        raise FedError(f"停止：{car} 的校準窗太少")
    cal_a = {c: z[f"cal_a|{c}"][mine["cal_a"]] for c in comps}

    def fused(part, keep=None):
        raw = {c: z[f"{part}|{c}"] for c in comps}
        raw = raw if keep is None else {c: v[keep] for c, v in raw.items()}
        return G.finite(G.fuse(cal_a, raw), part)

    files = {n: fused(f"rec|{n}", windows[f"clean|{n}|index"]) for n in mock.CLEAN}
    scores = {"cal_b": fused("cal_b", mine["cal_b"]), "dev": fused("dev"), "files": files}
    row = mock.metrics(scores, windows["dev_label"])
    normal, home = windows["dev_label"] == 0, windows["dev_car"] == car
    own = row["threshold_own"]
    for key, part in (("fpr_home", normal & home), ("fpr_other", normal & ~home)):
        row[key] = G.alarm_rate(scores["dev"][part], own)
    return row


def average(rows):
    """5 台車等權平均。"""
    out = {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
    classes = rows[0]["per_class"]
    out["per_class"] = {
        c: {k: float(np.mean([r["per_class"][c][k] for r in rows])) for k in classes[c]}
        for c in classes
    }
    return out


def judge(b, c, d, central):
    """三個問題。界線在看到任何結果以前就寫死。"""
    one = G.interval(G.paired(d, c, "tpr10_at_fpr1"))
    fpr, guard = (G.interval(G.paired(d, b, k)) for k in ("fpr_other", "auroc10"))
    three = G.interval(G.paired(d, central, "auroc10"))
    if fpr["high"] < -G.TOL:
        kept = guard["low"] >= AUROC_MARGIN - G.TOL
        two = "聯邦有用" if kept else "誤報變少，但 AUROC 可能也掉了"
    else:
        two = "反而比較差" if fpr["low"] > G.TOL else "分不出來"
    return {
        "一": {
            "verdict": "知識包有用"
            if one["low"] > G.TOL
            else ("反而比較差" if one["high"] < -G.TOL else "分不出來"),
            "tpr10_at_fpr1": one,
            "auroc10": G.interval(G.paired(d, c, "auroc10")),
        },
        "二": {
            "verdict": two,
            "fpr_other": fpr,
            "auroc10": guard,
            "fpr_home": G.interval(G.paired(d, b, "fpr_home")),
            "tpr10_own": G.interval(G.paired(d, b, "tpr10_own")),
            "tpr10_at_fpr1": G.interval(G.paired(d, b, "tpr10_at_fpr1")),
        },
        "三": {
            "verdict": "AUROC 最多比集中練差 0.01"
            if three["low"] >= AUROC_MARGIN - G.TOL
            else ("AUROC 比集中練差" if three["high"] < -G.TOL else "分不出來"),
            "auroc10": three,
            "tpr10_at_fpr1": G.interval(G.paired(d, central, "tpr10_at_fpr1")),
        },
    }


def read_scores(folder, file, digest):
    path = folder / retest.score_file(file)
    if retest.sha(path) != digest:
        raise FedError(f"停止：{path} 跟打分時記下的不一樣")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def report(args):
    if args.out.exists():
        raise FedError(f"停止：{args.out} 已經存在，不覆蓋")
    plan, saved = (retest.read_json(args.scores / f"{n}.json") for n in ("result", "scores"))
    with np.load(args.scores / "windows.npz", allow_pickle=False) as z:
        windows = dict(z)
    check_owners(windows)
    cars = CAR_NAMES
    want = {f"{n}|{f[:-3]}" for n in names() for f in weight_files(n, cars)}
    if plan["smoke"] or set(plan["runs"]) != want:
        raise FedError(f"停止：{args.scores} 不是 {len(want)} 份權重的正式打分")
    groups = {g: {} for g in GROUPS}
    for name, (group, seed) in names().items():
        z = {}
        for file in weight_files(name, cars):
            key = f"{name}|{file[:-3]}"
            z[file[:-3]] = read_scores(args.scores, key, saved[key])
        rows = [car_metrics(z[c] if group == "B" else z["global"], windows, c) for c in cars]
        groups[group][seed] = average(rows) | {"cars": dict(zip(cars, rows, strict=True))}
    plan, old = (retest.read_json(args.central / f"{n}.json") for n in ("result", "scores"))
    if plan["smoke"] or plan.get("last") is not True or plan.get("unseen") is not False:
        raise FedError(f"停止：{args.central} 不是集中練最後一步的正式打分")
    central = {}
    with np.load(args.central / "windows.npz", allow_pickle=False) as z:
        same = ("dev_label", "dev_uid", "cal_a_recording", "cal_b_recording")
        for k in (*same, *(f"clean|{n}|index" for n in mock.CLEAN)):
            if not np.array_equal(z[k], windows[k]):
                raise FedError(f"停止：集中練的分數用的窗不一樣（{k}）")
    for (group, seed, _), run in mock.all_runs().items():
        if group == CENTRAL:
            who = plan["runs"].get(run, {})
            if [who.get(k) for k in ("group", "seed", "step")] != [CENTRAL, seed, CENTRAL_STEP]:
                raise FedError(f"停止：{run} 不是 {CENTRAL} 種子 {seed} 第 {CENTRAL_STEP:,} 步")
            z = read_scores(args.central, run, old[run])
            rows = [car_metrics(z, windows, c) for c in cars]
            central[seed] = average(rows) | {"cars": dict(zip(cars, rows, strict=True))}
    if tuple(sorted(central)) != SEEDS:
        raise FedError(f"停止：集中練要剛好是種子 {SEEDS}，收到 {sorted(central)}")
    result = {
        "groups": groups,
        "central": central,
        "judged": judge(groups["B"], groups["C"], groups["D"], central),
        "windows_per_car": {
            k: {c: int((windows[f"{k}_car"][keep] == c).sum()) for c in cars}
            for k, keep in (
                ("cal_a", slice(None)),
                ("cal_b", slice(None)),
                ("dev", windows["dev_label"] == 0),
            )
        },
        "script_sha256": retest.sha(__file__),
    }
    args.out.mkdir(parents=True)
    retest.write_json(args.out / "result.json", result)
    (args.out / "README.md").write_text(readme(result), encoding="utf-8")
    print(f"寫好 {args.out / 'README.md'}")


def show(ci, points=True):
    f = 100 if points else 1
    fmt = "{:+.2f}" if points else "{:+.4f}"
    low, high = (fmt.format(f * ci[k]) for k in ("low", "high"))
    return f"{fmt.format(f * ci['mean'])} [{low}, {high}]"


def readme(result):
    out = ["# 聯邦式學習（2.3-25，只用模擬考）", "", "5 台車等權平均，種子 0～4 的平均。", ""]
    who = {"B": "每台車自己練＋知識包", "C": "聯邦，沒有知識包", "D": "聯邦＋知識包"}
    rows = []
    for key, label in [*who.items(), ("central", "集中練＋知識包（最後一步）")]:
        per = result["central"] if key == "central" else result["groups"][key]
        mean = {k: np.mean([m[k] for m in per.values()]) for k in KEYS}
        rows.append([label, f"{mean['auroc10']:.4f}", *(mock.pct(mean[k]) for k in KEYS[1:])])
    head = ["", "10 類 AUROC", "誤報 1% 的偵測率", "自己門檻的偵測率", "攻擊前誤報"]
    out += mock.table([*head, "自己路況的誤報", "別台車的路況的誤報"], rows)
    j = result["judged"]
    out += [
        f"1. 知識包在聯邦下（D − C）：**{j['一']['verdict']}**。"
        f"誤報 1% 的偵測率 {show(j['一']['tpr10_at_fpr1'])} 個百分點。",
        f"2. 聯邦對每台車自己練（D − B）：**{j['二']['verdict']}**。"
        f"別台車的路況的誤報 {show(j['二']['fpr_other'])} 個百分點；"
        f"AUROC {show(j['二']['auroc10'], False)}；"
        f"自己門檻的偵測率 {show(j['二']['tpr10_own'])} 個百分點（只報，不判）。",
        f"3. 對集中練（D − 集中）：**{j['三']['verdict']}**。"
        f"AUROC {show(j['三']['auroc10'], False)}；"
        f"誤報 1% 的偵測率 {show(j['三']['tpr10_at_fpr1'])} 個百分點（只報，不判）。",
        "",
    ]
    counts = result["windows_per_car"]
    out += mock.table(
        ["窗數", *counts["dev"]], [[k, *(f"{v:,}" for v in x.values())] for k, x in counts.items()]
    )
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="what", required=True)
    for name, run in (("jobs", jobs), ("score", score), ("report", report)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        if name != "report":
            p.add_argument("--smoke", action="store_true")
        if name != "jobs":
            p.add_argument("--out", type=Path, required=True)
        if name == "report":
            p.add_argument("--scores", type=Path, required=True)
            p.add_argument("--central", type=Path, required=True)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
