"""4.4-3：斷線的實驗，單機模擬的部分：排程、工作清單、打分、報表。只用模擬考，不讀考卷的窗。

    PYTHONPATH=src:scripts python scripts/student_offline.py plans --out docs/steps    # 只做一次
    PYTHONPATH=src:scripts python scripts/student_offline.py jobs [--smoke]    # 練 5 次、打分 5 次
    PYTHONPATH=src:scripts python scripts/student_offline.py score --seed 0 --out <分數>/s0
    PYTHONPATH=src:scripts python scripts/student_offline.py start --out <結果>    # 斷線以前一樣嗎
    PYTHONPATH=src:scripts python scripts/student_offline.py report --scores <分數> \\
        --fed <2.3-25 的分數> --out <結果>
    PYTHONPATH=src:scripts python scripts/student_offline.py platform \\
        --platform <伺服器的資料夾> --scores <分數> --out <新資料夾>

甲＝沒有斷線（2.3-25 的 D，已經有的）。丙＝照排程斷線，沒趕上的更新不用。種子 0～4，同種子相減。
規則和界線寫在 docs/steps/4.4-3-offline.md，這裡的 ``judge`` 照抄。

``score`` 把 60 輪的全域模型都打分。第 60 輪的拿來判定；其他輪次拿來看「斷線的車手上那一版舊模型，
比當時最新的差多少」。輪次在程式裡從 0 算，寫給人看的都從 1 算。
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import student_federated as fed
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_score_parts as parts

from canfl.fleet import faults
from canfl.student import gates as G
from canfl.types import from_npz

RUNS, SEEDS, ROUNDS, WARM = rr_jobs.RUNS, G.SEEDS, fed.ROUNDS, 50
ROOT = "student-offline-20270102"
PLANS = Path("docs/steps")
FORMAL = Path("results/student-federated-20270101/result.json")  # 甲：2.3-25 登記的結果
SPLIT = Path("results/student-score-parts-20270101/result.json")  # 記著甲的分數清單的 sha256
SHORT, BATCH = (6, 3, 0.01), 32  # 試跑：6 輪，後 3 輪加知識包，每輪練 1%
MARGIN = -0.01  # 跟 2.3-25 的護欄、第三題同一條線
KEYS = ("auroc10", "tpr10_at_fpr1", "fpr_other", "fpr_home", "fpr_own", "tpr10_own")
SHOWN = ("auroc10", "tpr10_at_fpr1", "fpr_other")
PHASES = {
    "before": "兩版都還沒學過老師教的分數",
    "missed": "最新版學過了，車上那一版還沒有",
    "after": "兩版都學過了",
}
Stop = fed.FedError


# ---- 排程 ----


def misses_the_start(plan) -> bool:
    """有沒有車在第 51 輪（開始加知識包的那一輪）離線，後來還有連回來。"""
    later = range(WARM + 1, ROUNDS)
    return any(WARM in x and any(r not in x for r in later) for x in plan["offline"].values())


def choose(cars) -> dict:
    """{訓練種子: 排程}。排程種子從 0 往上數，第一份有車錯過第 51 輪的給訓練種子 0，
    接著四份照順序給 1～4。"""
    first = 0
    while not misses_the_start(faults.stretches(cars, ROUNDS, first)):
        first += 1
    return {s: faults.stretches(cars, ROUNDS, first + s) for s in SEEDS}


def short_plan(cars) -> dict:
    """試跑用：第一份「有一輪沒有人在，而且有車在第一個加知識包的輪次離線」的。"""
    for seed in range(1000):
        plan = faults.stretches(cars, SHORT[0], seed, away=3, parts=2)
        if [] in faults.arrived(plan) and any(SHORT[1] in x for x in plan["offline"].values()):
            return plan
    raise Stop("停止：找不到試跑的排程")


def plan_file(seed):
    return PLANS / (
        f"4.4-3-offline-s{seed}.json" if seed is not None else "4.4-3-offline-smoke.json"
    )


def plan_text(plan) -> str:
    """一台車一行，人也讀得懂。"""
    lines = [f' "{k}": {json.dumps(v)}' for k, v in plan.items() if k != "offline"]
    cars = ",\n".join(f'  "{c}": {json.dumps(r)}' for c, r in plan["offline"].items())
    return "{\n" + ",\n".join([*lines, f' "offline": {{\n{cars}\n }}']) + "\n}\n"


def plans(args):
    for seed, plan in {**choose(fed.CAR_NAMES), None: short_plan(fed.CAR_NAMES)}.items():
        path = args.out / plan_file(seed).name
        if path.exists():
            raise Stop(f"停止：{path} 已經存在，不覆蓋")
        path.write_text(plan_text(plan), encoding="utf-8")
        print(f"{path}：排程種子 {plan['seed']}")


# ---- 工作清單 ----


def run_name(seed):
    return f"D-offline-s{seed}"


def root(smoke):
    return RUNS / (f"{ROOT}-smoke" if smoke else ROOT)


def jobs(args):
    short = f" --smoke --short {' '.join(map(str, SHORT))}" if args.smoke else ""
    for s in SEEDS[:1] if args.smoke else SEEDS:
        plan, name = plan_file(None if args.smoke else s), run_name(s)
        train = [
            f"{rr_jobs.env()} -m canfl.student.fm_fed --group D --seed {s} --offline {plan}",
            f"--cars {fed.CAR_MAP} --shared {rr_jobs.SHARED}",
            f"--calibration {rr_jobs.CALIBRATION} --pack {fed.PACK}",
            f"--out {root(args.smoke)}/runs/{name}{short}",
        ]
        print(rr_jobs.line(name, " ".join(train)))
        test = f"{rr_jobs.env()} scripts/student_offline.py score --seed {s}"
        test += f" --out {root(args.smoke)}/mock/s{s}" + " --smoke" * args.smoke
        print(rr_jobs.line(f"{name}-score", test, after=name))


# ---- 打分 ----


def learned(plan, warm) -> int:
    """練完幾輪以後的全域模型，才有老師教的分數可以用。"""
    return faults.learned_in(plan, warm) + 1


def without_cuts(seed):
    """甲的同一個種子的資料夾。"""
    return RUNS / fed.ROOT / f"runs/D-s{seed}"


def models(folder, seed, smoke=False) -> dict:
    """{名稱: 每一輪的全域模型是哪個檔、sha256、有沒有學過老師教的分數}。設定不對就停。

    丙的設定（車、窗、知識包、每輪練多少、優化器……）要跟甲同一個種子的每一項都一樣，只差排程。
    """
    if not (folder / "metrics.json").is_file():
        raise Stop(f"停止：{folder} 沒有練完")
    config = retest.read_json(folder / "config.json")
    plan = retest.read_json(plan_file(None if smoke else seed))
    rounds, warm = SHORT[:2] if smoke else (ROUNDS, WARM)
    want = retest.read_json(without_cuts(seed) / "config.json")
    want |= {"offline": plan, "short": [str(x) for x in SHORT] if smoke else None}
    want |= {"commit": config["commit"], "smoke": smoke}
    if smoke:
        steps = {c: math.ceil(SHORT[2] * n / BATCH) for c, n in want["cars"].items()}
        want |= {"rounds": rounds, "score_from_round": warm + 1}
        want |= {"share_per_round": SHORT[2], "steps_per_round": steps}
    wrong = sorted(k for k in {*want, *config} if config.get(k) != want.get(k))
    if wrong or len(config["commit"]) != 40:
        raise Stop(f"停止：{folder} 的設定跟甲或登記的不一樣（{wrong}）")
    out = {}
    for r in range(1, rounds + 1):
        file = f"rounds/{r:02d}.pt"
        about = {"run": folder.name, "file": file, "head": r >= learned(plan, warm)}
        out[f"{folder.name}|{r:02d}"] = about | {"sha256": retest.sha(folder / file)}
    return out


def score(args):
    folder = root(args.smoke) / "runs" / run_name(args.seed)
    runs = models(folder, args.seed, args.smoke)
    windows, torch, score_weights = fed.prepare()

    def score_one(_, info):
        return score_weights(torch.load(folder / info["file"], weights_only=True), info["head"])

    plan = {"smoke": args.smoke, "seed": args.seed, "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    retest.score_all(args.out, plan | {"script_sha256": retest.sha(__file__)}, windows, score_one)


# ---- 報表（只用 numpy） ----


def read_windows(folder):
    with np.load(folder / "windows.npz", allow_pickle=False) as z:
        return dict(z)


def same_windows(a, b, folder):
    if set(a) != set(b) or not all(np.array_equal(a[k], b[k]) for k in a):
        raise Stop(f"停止：{folder} 用的窗跟 2.3-25 打分時不一樣")


def read_offline(folder, seed, windows):
    """丙的一個種子：{練完幾輪: 分數}。試跑的、少一輪的、窗不一樣的、權重後來變過的都不收。"""
    plan, saved = (retest.read_json(folder / f"{n}.json") for n in ("result", "scores"))
    want = {f"{run_name(seed)}|{r:02d}": r for r in range(1, ROUNDS + 1)}
    if plan["smoke"] or plan["seed"] != seed or set(plan["runs"]) != set(want):
        raise Stop(f"停止：{folder} 不是種子 {seed} 的 {ROUNDS} 輪正式打分")
    if plan["runs"] != models(root(False) / "runs" / run_name(seed), seed):
        raise Stop(f"停止：{folder} 打分的權重跟現在的訓練資料夾對不上")
    same_windows(windows, read_windows(folder), folder)
    return {r: fed.read_scores(folder, name, saved[name]) for name, r in want.items()}


def few(row):
    return {k: float(row[k]) for k in KEYS}


def finals(windows, reference, offline) -> dict:
    """第 60 輪的模型，三種用法各自的成績：甲、丙、同種子相減。"""
    out = {}
    for way, kinds in parts.WAYS.items():
        rows = {
            g: {
                s: fed.average(
                    [fed.car_metrics(parts.only(z[s], kinds), windows, c) for c in fed.CAR_NAMES]
                )
                for s in SEEDS
            }
            for g, z in (("甲", reference), ("丙", offline))
        }
        gaps = {k: G.interval(G.paired(rows["丙"], rows["甲"], k)) for k in KEYS}
        out[way] = {"groups": rows, "丙-甲": gaps}
    return out


def flat(x, name=""):
    """一層一層的字典攤平成 {路徑: 數字}。"""
    if not isinstance(x, dict):
        return {name: x}
    return {k: v for key, value in x.items() for k, v in flat(value, f"{name}/{key}").items()}


def check_reference(folder, reference, windows):
    """甲的分數不能拿錯。分數清單（裡面有每個分數檔的 sha256）要是 1/1 拆開兩個分數時用的那一份；
    每個種子、每台車的每一個數字（門檻、每一類、每一檔誤報幾窗……）要跟 2.3-25 登記的結果一樣。"""
    if retest.sha(folder / "scores.json") != retest.read_json(SPLIT)["scores_sha256"]["fed"]:
        raise Stop(f"停止：{folder} 不是 2.3-25 的那一份分數")
    formal = retest.read_json(FORMAL)["groups"]["D"]
    for s, z in reference.items():
        for car in fed.CAR_NAMES:
            a, b = flat(fed.car_metrics(z, windows, car)), flat(formal[str(s)]["cars"][car])
            if set(a) != set(b) or any(abs(a[k] - b[k]) > 1e-12 for k in a):
                raise Stop(f"停止：甲的種子 {s}、{car} 跟 2.3-25 登記的結果不一樣")


def judge(final) -> dict:
    """唯一的判定。界線在看到任何結果以前就寫死。"""
    gap = final["both"]["丙-甲"]["auroc10"]
    good = gap["low"] >= MARGIN - G.TOL
    low = f"五個種子的 95% 區間下限是 {gap['low']:+.4f}，"
    words = low + ("沒有低於 −0.01" if good else "低於 −0.01：這五次不能排除掉超過 0.01")
    return {"passed": bool(good), "verdict": words, "auroc10": gap}


def old_models(windows, seed, plan, scores) -> list[dict]:
    """斷線的車每一個離線的輪次：手上那一版，和在線的車同一輪在用的最新版，各自的成績。"""
    from_ = learned(plan, WARM)
    cache = {}

    def metrics(k, car):
        """練完 k 輪的全域模型，用這台車自己的校準窗。"""
        if (k, car) not in cache:
            cache[k, car] = few(fed.car_metrics(scores[k], windows, car))
        return cache[k, car]

    rows = []
    for car, got in faults.in_use(plan).items():
        for r, old in enumerate(got):
            if old == r:
                continue  # 在線，或這一段的第一輪：手上就是最新的
            phase = "before" if r < from_ else "missed" if old < from_ else "after"
            row = {"seed": seed, "car": car, "round": r + 1, "behind": r - old, "phase": phase}
            rows.append(row | {"old": metrics(old, car), "new": metrics(r, car)})
    return rows


def pooled(rows) -> dict:
    """幾筆、兩版各自的平均、平均差（舊 − 新）。"""
    out = {"n": len(rows)}
    for side in ("old", "new"):
        out[side] = {k: float(np.mean([x[side][k] for x in rows])) for k in KEYS}
    return out | {"gap": {k: out["old"][k] - out["new"][k] for k in KEYS}}


def report(args):
    if args.out.exists():
        raise Stop(f"停止：{args.out} 已經存在，不覆蓋")
    _, saved = fed.read_formal(args.fed)
    windows = read_windows(args.fed)
    fed.check_owners(windows)
    names = {s: f"D-s{s}|global" for s in SEEDS}
    reference = {s: fed.read_scores(args.fed, n, saved[n]) for s, n in names.items()}
    check_reference(args.fed, reference, windows)
    used, last, rows = {}, {}, []
    for s in SEEDS:
        used[s] = retest.read_json(plan_file(s))
        scores = read_offline(args.scores / f"s{s}", s, windows)
        last[s] = scores[ROUNDS]
        rows += old_models(windows, s, used[s], scores)
    final = finals(windows, reference, last)
    result = {
        "judged": judge(final),
        "final": final,
        "old_models": {p: pooled(x) for p in PHASES if (x := [r for r in rows if r["phase"] == p])},
        "by_round": {
            r: pooled(x)
            for r in range(WARM + 1, ROUNDS + 1)
            if (x := [row for row in rows if row["round"] == r])
        },
        "rows": rows,
        "plans": used,
        "script_sha256": retest.sha(__file__),
    }
    args.out.mkdir(parents=True)
    retest.write_json(args.out / "result.json", result)
    (args.out / "README.md").write_text(readme(result), encoding="utf-8")
    print(f"寫好 {args.out / 'README.md'}")


def value(x, key):
    return f"{x:.4f}" if key.startswith("auroc") else mock.pct(x)


def spans(gone) -> str:
    """[3, 4, 9] → 「4–5、10」（從 1 算）。"""
    starts = sorted(faults.first_rounds(gone))
    ends = [next(r for r in range(s, max(gone) + 2) if r not in gone) for s in starts]
    return "、".join(
        f"{s + 1}–{e}" if e > s + 1 else f"{s + 1}" for s, e in zip(starts, ends, strict=True)
    )


def readme(result) -> str:
    j, out = result["judged"], ["# 斷線的實驗（4.4-3，單機模擬，只用模擬考）", ""]
    out += [
        "甲＝沒有斷線（2.3-25 的 D）；丙＝每台車 60 輪裡斷 18 輪，沒趕上的更新不用。",
        "第 60 輪的全域模型，5 台車各自校準、等權平均，種子 0～4。",
        "",
        f"**判定：{'過' if j['passed'] else '沒過'}。{j['verdict']}。** "
        f"AUROC 丙 − 甲 {fed.show(j['auroc10'], False)}。",
        "",
    ]
    head = ["", "", "10 類 AUROC", "誤報 1% 的偵測率", "別台車路況的誤報"]
    table = []
    for way, found in result["final"].items():
        for g, per in found["groups"].items():
            cells = (value(np.mean([m[k] for m in per.values()]), k) for k in SHOWN)
            table.append([parts.TITLES[way], g, *cells])
        gaps = (fed.show(found["丙-甲"][k], not k.startswith("auroc")) for k in SHOWN)
        table.append(["", "丙 − 甲", *gaps])
    out += mock.table(head, table)
    out += ["## 斷線的時候，車上那一版舊模型（只列出來，不判定）", ""]
    out += [
        "事後用存下來的模型算的，跑的時候沒有開偵測程式。一筆＝一台車的一個離線輪次；",
        "「最新版」是在線的車同一輪在用的。每一段的第一輪手上就是最新版，不列。",
        "",
    ]
    head = [
        "",
        "幾筆",
        *(f"{t}：舊／最新" for t in ("AUROC", "誤報 1% 的偵測率", "別台車路況的誤報")),
    ]

    def pairs(x):
        return [f"{value(x['old'][k], k)}／{value(x['new'][k], k)}" for k in SHOWN]

    out += mock.table(
        head, [[PHASES[p], x["n"], *pairs(x)] for p, x in result["old_models"].items()]
    )
    out += mock.table(
        ["第幾輪", *head[1:]], [[r, x["n"], *pairs(x)] for r, x in result["by_round"].items()]
    )
    out += ["## 排程（輪次從 1 算）", ""]
    rows = []
    for s, plan in result["plans"].items():
        empty = sum(not came for came in faults.arrived(plan))
        rows.append([s, plan["seed"], *(spans(x) for x in plan["offline"].values()), empty])
    cars = list(next(iter(result["plans"].values()))["offline"])
    out += mock.table(["種子", "排程種子", *cars, "沒有人交的輪次"], rows)
    return "\n".join(out)


# ---- 斷線以前的輪次 ----


def start(args):
    """每個種子在第一次有車斷線以前，丙和甲的全域模型差多少。同一種顯示卡、同一套程式，應該一樣。
    只拿來核對，不判定。"""
    import torch

    if args.out.exists():
        raise Stop(f"停止：{args.out} 已經存在，不覆蓋")
    found = {}
    for s in SEEDS:
        plan = retest.read_json(plan_file(s))
        first = min(min(gone) for gone in plan["offline"].values())
        folders, found[s] = (root(False) / "runs" / run_name(s), without_cuts(s)), {}
        for r in range(1, first + 1):
            a, b = (torch.load(f / f"rounds/{r:02d}.pt", weights_only=True) for f in folders)
            found[s][r] = max(float((a[k].double() - b[k].double()).abs().max()) for k in b)
    args.out.mkdir(parents=True)
    retest.write_json(args.out / "start.json", found)
    print(json.dumps(found, indent=1))


# ---- 平台那一場的最後一版 ----


def platform(args):
    """平台（CPU）最後一版的成績，放在種子 0 的正式模擬（顯示卡）旁邊。只列出來，不判定。"""
    from platform_check import same_settings, versions  # 會匯入 torch

    if args.out.exists():
        raise Stop(f"停止：{args.out} 已經存在，不覆蓋")
    config = retest.read_json(args.platform / "config.json")
    simulation = root(False) / "runs" / run_name(0)
    same_settings(simulation, args.platform, ROUNDS)
    models(simulation, 0)
    last = versions(args.platform, config)[ROUNDS]
    path = args.platform / f"models/v{last:03d}.npz"
    weights, meta = from_npz(path.read_bytes())
    if meta["version"] != last:
        raise Stop(f"停止：{path} 裡面不是第 {last} 版")
    windows, torch, score_weights = fed.prepare()
    old = read_offline(args.scores / "s0", 0, windows)[ROUNDS]
    head = ROUNDS >= learned(config["faults"], WARM)
    new = score_weights({k: torch.from_numpy(v) for k, v in weights.items()}, head)
    result = {k: v for k, v in fed.compare_one(old, new, windows).items() if k != "passed"}
    result |= {"version": last, "weights": str(path), "sha256": retest.sha(path)}
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / "scores.npz", **new)
    retest.write_json(args.out / "result.json", result)
    print(json.dumps({k: result[k] for k in ("version", "simulation", "platform")}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="what", required=True)
    every = {"plans": plans, "jobs": jobs, "score": score, "start": start, "report": report}
    every["platform"] = platform
    for name, run in every.items():
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        if name in ("jobs", "score"):
            p.add_argument("--smoke", action="store_true")
        if name != "jobs":
            p.add_argument("--out", type=Path, required=True)
        if name == "score":
            p.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if name in ("report", "platform"):
            p.add_argument("--scores", type=Path, required=True)
        if name == "report":
            p.add_argument("--fed", type=Path, required=True)
        if name == "platform":
            p.add_argument("--platform", type=Path, required=True)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
