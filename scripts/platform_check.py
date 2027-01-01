"""4.4：平台（一個伺服器程式＋每台車一個程式，走 HTTP）跟單機模擬，逐位元比每一輪的全域模型。

    PYTHONPATH=src:scripts python scripts/platform_check.py run --out <資料夾>
    PYTHONPATH=src:scripts python scripts/platform_check.py run --out <資料夾> --together \\
        --rounds 60 --warm 50 --share 0.30 --minutes 900 --need-gib 16    # 4.4-2：完整的 60 輪
    PYTHONPATH=src:scripts python scripts/platform_check.py compare \\
        --sim <模擬的資料夾> --platform <平台的資料夾> --rounds <比到第幾輪> --out <資料夾>

``run``：匯出車隊的檔、跑模擬、跑平台，最後比。``--together``：模擬放在旁邊跟平台一起跑（模擬
只有一條執行緒、五台車輪流練，比平台久很多）。``compare``：兩邊都已經跑好，只比。
``--offline <排程> --deadline <秒> <秒>``（4.4-3）：兩邊照同一份排程斷線，平台每一輪固定時間到
才平均（只填空的輪次、加知識包的輪次各一個秒數）。沒有人交的那一輪版本不變，所以比的時候照平台的
紀錄找那一輪是第幾版。

只用 CPU，每個程式 1 條執行緒：執行緒數不同，浮點數加總的順序就不同，最後一位會不一樣。
縮短版：預設 4 輪，後 2 輪加知識包，每輪練 5% 的窗。只拿來確認平台算的跟模擬一樣，不打成績。
怎樣算過寫在 docs/steps/4.4-1-platform-vs-simulation.md。
"""

import argparse
import json
import multiprocessing
import os
import platform as machine
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import student_federated as fed
import student_rerun_jobs as rr_jobs
import torch
import yaml

from canfl import events
from canfl.events import memory_left
from canfl.fleet import export
from canfl.student import data, fm_fed
from canfl.teacher import run
from canfl.types import from_npz

SOURCES = {"shared": rr_jobs.SHARED, "calibration": rr_jobs.CALIBRATION, "pack": fed.PACK}


def note(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


# ---- 比 ----


def stop(text):
    raise SystemExit(f"停止：{text}")


def same_settings(sim: Path, platform: Path, rounds: int):
    """兩邊要是同一組設定跑出來的，不然一樣或不一樣都沒有意思。"""
    a = json.loads((sim / "config.json").read_text(encoding="utf-8"))
    b = json.loads((platform / "config.json").read_text(encoding="utf-8"))
    pack_from = {"D": b["scores_from"] + 1, "C": None}[a["group"]]
    pairs = {
        "種子": (a["seed"], b["seed"]),
        "車和順序": (list(a["cars"]), list(b["cars"])),
        "每台車的窗數": (a["cars"], b["held"]),
        "每輪練多少": (a["share_per_round"], b["share"]),
        "第幾輪開始加知識包": (a["score_from_round"], pack_from),
        "有沒有知識包": (a["pack"] is not None, b["pack"] is not None),
        "本地的窗": (a["local_uid_sha256"], b["local_uid_sha256"]),
        "知識包的窗": (a["pack_uid_sha256"], b["pack"] and b["pack_uid_sha256"]),
        "斷線的排程": (a.get("offline"), b.get("faults")),
    }
    wrong = {k: v for k, v in pairs.items() if v[0] != v[1]}
    if wrong:
        stop(f"兩邊的設定不一樣，{wrong}")
    if min(a["rounds"], b["rounds"]) < rounds:
        stop(f"要比 {rounds} 輪，可是模擬只有 {a['rounds']} 輪、平台 {b['rounds']} 輪")


def versions(platform: Path, config: dict) -> dict[int, int]:
    """{第幾輪（從 1 算）: 這一輪平均完是第幾版}。沒有斷線的排程，第幾輪就要是第幾版。"""
    version, out = config["first_round"], {}
    for e in events.read(platform / "coordinator.jsonl"):
        if e["event"] == "aggregate":
            version = version if e["new_version"] is None else e["new_version"]
            out[e["round"] + 1] = version
    if not config.get("faults") and any(r != v for r, v in out.items()):
        stop(f"沒有斷線的排程，可是有一輪沒有新的版本，{out}")
    return out


def compare(sim: Path, platform: Path, rounds: int) -> list[dict]:
    """到第 ``rounds`` 輪為止，一輪一列：有沒有逐位元一樣、不一樣的陣列、差最多多少。

    少一個檔、少一個陣列就停：陣列要跟平台的第一個模型（從車隊的檔來的）名稱和形狀一樣。
    """
    same_settings(sim, platform, rounds)
    config = json.loads((platform / "config.json").read_text(encoding="utf-8"))
    begin, version = config["first_round"], versions(platform, config)
    first, _ = from_npz((platform / f"models/v{begin:03d}.npz").read_bytes())
    form = {k: (v.dtype, v.shape) for k, v in first.items()}
    rows = []
    for r in range(begin + 1, rounds + 1):
        want = torch.load(sim / f"rounds/{r:02d}.pt", weights_only=True)
        want = {k: v.numpy() for k, v in want.items()}
        if r not in version:
            stop(f"平台沒有第 {r} 輪平均完的紀錄")
        v = version[r]
        got, meta = from_npz((platform / f"models/v{v:03d}.npz").read_bytes())
        if meta != {"version": v}:
            stop(f"v{v:03d}.npz 不是第 {v} 版")
        for side, weights in (("模擬", want), ("平台", got)):
            if {k: (v.dtype, v.shape) for k, v in weights.items()} != form:
                stop(f"第 {r} 輪，{side}的陣列名稱、型別或形狀跟初始模型不一樣")
        wrong = [k for k, v in want.items() if got[k].tobytes() != v.tobytes()]
        gaps = [np.abs(got[k].astype(np.float64) - want[k]).max() for k in wrong]
        row = {"round": r, "version": v, "same": not wrong, "different": wrong}
        rows.append(row | {"max_gap": float(max(gaps, default=0))})
    return rows


# ---- 平台 ----


def peak_mib(pid):
    """這個程式到目前為止最多用過多少記憶體。已經結束就是 None。"""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return None
    return next((int(x.split()[1]) / 1024 for x in lines if x.startswith("VmHWM")), None)


def keep_free(gib: float):
    """共用機器：剩不到 ``gib`` 就停，不要把別人的程式擠掉。"""
    if memory_left() < gib:
        stop(f"整台機器只剩 {memory_left():.1f} GiB，要留 {gib} GiB")


def wait_all(programs: dict, seconds: float, keep_gib: float = 0) -> dict:
    """等每個程式結束；回傳 {名字: 記憶體最高用量 MiB}。有一個失敗、逾時、記憶體不夠就停。"""
    peaks, end = dict.fromkeys(programs, 0.0), time.monotonic() + seconds
    while True:
        codes = {name: p.poll() for name, p in programs.items()}
        for name, p in programs.items():
            peaks[name] = max(peaks[name], peak_mib(p.pid) or 0)
        failed = {k: v for k, v in codes.items() if v not in (None, 0)}
        if failed:
            stop(f"程式失敗 {failed}")
        if all(v == 0 for v in codes.values()):
            return peaks
        if time.monotonic() > end:
            stop(f"等了 {seconds:.0f} 秒還沒跑完，{codes}")
        keep_free(keep_gib)
        time.sleep(0.2)


def server_address(server, log: Path, seconds: float = 120) -> str:
    """伺服器啟動以後會在第一行印出網址。"""
    end = time.monotonic() + seconds
    while True:
        address = next((w for w in log.read_text("utf-8").split() if w.startswith("http://")), None)
        if address is not None:
            return address
        if server.poll() is not None or time.monotonic() > end:
            stop(f"伺服器沒有啟動，看 {log}")
        time.sleep(0.1)


def run_platform(out: Path, fleet: Path, args) -> dict:
    """伺服器和每台車各一個程式；設定檔、紀錄、輸出都在 ``out``。"""
    cars = list(json.loads((fleet / "fleet.json").read_text(encoding="utf-8"))["cars"])
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    out.mkdir()
    settings = {"run": "check", "fleet": str(fleet), "pack": "K-all", "seed": args.seed}
    settings |= {"rounds": args.rounds, "scores_from": args.warm, "share": args.share}
    patience = {}
    if args.offline:
        plan = json.loads(args.offline.read_text(encoding="utf-8"))
        settings |= {"faults": str(args.offline.resolve()), "check_version": True}
        settings |= dict(zip(("deadline_s", "deadline_scores_s"), args.deadline, strict=True))
        settings["wait_deadline"] = True
        # 車子要等得比任何一段斷線都久，不然會自己結束；這裡用它全部的離線輪數來算
        most = max(len(rounds) for rounds in plan["offline"].values())
        patience = {"patience_s": (most + 2) * max(args.deadline)}
    (out / "run.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    command = [sys.executable, "-m", "canfl.fl", "--config", str(out / "run.yaml")]
    command += ["--out", str(out / "server"), "--port", "0"]
    log = (out / "server.log").open("w", encoding="utf-8")
    programs = {"server": subprocess.Popen(command, env=env, stdout=log, stderr=log)}
    try:
        address = server_address(programs["server"], out / "server.log")
        for car in cars:
            keep_free(args.keep_gib)
            config = {"run": "check", "car": car, "server": address, "seed": args.seed}
            config |= {"data": str(fleet / "cars" / car), "log": str(out / f"{car}.jsonl")}
            config |= patience
            (out / f"{car}.yaml").write_text(yaml.safe_dump(config | {"threads": 1}), "utf-8")
            line = [sys.executable, "-m", "canfl.car", "--config", str(out / f"{car}.yaml")]
            programs[car] = subprocess.Popen(line, env=env)
        return wait_all(programs, args.minutes * 60, args.keep_gib)
    finally:
        for p in programs.values():
            p.kill()
        log.close()


def speed(out: Path, cars) -> dict:
    """每台車一步要幾秒：{車: {"fill": 只填空, "pack": 加知識包}}，從車端的紀錄算。"""
    result = {}
    for car in cars:
        seconds = {"fill": [0.0, 0], "pack": [0.0, 0]}
        for e in events.read(out / f"{car}.jsonl"):
            if e["event"] == "train_done" and not e["abandoned"]:
                kind = seconds["pack" if "fm_score_msg" in e["loss"] else "fill"]
                kind[0] += e["train_s"]
                kind[1] += e["n_trained"] // data.BATCH
        result[car] = {k: round(s / n, 3) for k, (s, n) in seconds.items() if n}
    return result


# ---- 報表 ----


def cpu_name():
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return machine.processor()
    return next((x.partition(": ")[2] for x in lines if x.startswith("model name")), "")


def write_report(out: Path, rows, extra: dict) -> bool:
    passed = all(r["same"] for r in rows)
    about = {"cpu": cpu_name(), "python": machine.python_version(), "torch": torch.__version__}
    about |= {"numpy": np.__version__, "commit": run.commit()}
    result = {"passed": passed, "rounds": rows, "about": about} | extra
    data.write_json(out / "result.json", result)
    text = ["# 平台跟單機模擬比（4.4）", "", f"**{'過' if passed else '沒過'}**", ""]
    text += ["| 輪 | 第幾版 | 逐位元一樣 | 不一樣的陣列 | 最大的差 |", "|---:|---:|---|---:|---:|"]
    for r in rows:
        cells = (r["round"], r["version"], "是" if r["same"] else "不是", len(r["different"]))
        text.append("| " + " | ".join(map(str, cells)) + f" | {r['max_gap']:.2e} |")
    text += ["", "```json", json.dumps(about | extra, ensure_ascii=False, indent=2), "```", ""]
    (out / "README.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text), flush=True)
    return passed


def check(args):
    args.out.mkdir(parents=True)  # 不蓋掉舊的
    torch.set_num_threads(1)
    keep_free(args.keep_gib + args.need_gib)
    fleet, sim, out = (args.out / name for name in ("fleet", "sim", "platform"))
    common = ["--cars", args.cars, "--shared", args.shared, "--calibration", args.calibration]
    common += ["--pack", args.pack]
    note("匯出車隊的檔")
    export.main([str(x) for x in (*common, "--seeds", args.seed, "--out", fleet)])
    short = ("--short", args.rounds, args.warm, args.share)
    short += ("--offline", args.offline) if args.offline else ()
    line = (*common, "--group", "D", "--seed", args.seed, "--device", "cpu", "--smoke", *short)
    note("單機模擬")
    # 從這個程式分出去，所以套件、資料、執行緒數都一樣；跟平台一樣看著它的記憶體和時間
    simulation = multiprocessing.get_context("fork").Process(
        target=fm_fed.main, args=([str(x) for x in (*line, "--out", sim)],)
    )
    start, times, limit = time.monotonic(), {}, (args.minutes * 60, args.keep_gib)
    simulation.start()
    simulation.poll = lambda: simulation.exitcode

    def simulated():
        used = wait_all({"simulation": simulation}, *limit)
        times["simulation_s"] = round(time.monotonic() - start)
        return used

    try:
        peaks = {} if args.together else simulated()
        note("平台")
        begin = time.monotonic()
        peaks |= run_platform(out, fleet, args)
        times["platform_s"] = round(time.monotonic() - begin)
        note("平台跑完")
        peaks |= simulated() if args.together else {}
    finally:
        simulation.kill()
    extra = {"rounds_warm_share": [args.rounds, args.warm, args.share], "seed": args.seed}
    if args.offline:
        extra |= {"offline": str(args.offline), "deadline_s": args.deadline}
    extra |= times | {"peak_mib": {k: round(v) for k, v in peaks.items()}}
    extra["seconds_per_step"] = speed(out, [k for k in peaks if k not in ("server", "simulation")])
    note("比")
    return write_report(args.out, compare(sim, out / "server", args.rounds), extra)


def only_compare(args):
    args.out.mkdir(parents=True)
    extra = {"sim": str(args.sim), "platform": str(args.platform)}
    return write_report(args.out, compare(args.sim, args.platform, args.rounds), extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="what", required=True)
    full = sub.add_parser("run")
    full.add_argument("--cars", type=Path, default=Path(fed.CAR_MAP))
    for name, path in SOURCES.items():
        full.add_argument(f"--{name}", type=Path, default=path)
    full.set_defaults(do=check)
    full.add_argument("--rounds", type=int, default=4)
    full.add_argument("--warm", type=int, default=2, help="前幾輪不加知識包")
    full.add_argument("--share", type=float, default=0.05)
    full.add_argument("--seed", type=int, default=0)
    full.add_argument("--together", action="store_true", help="模擬跟平台同時跑")
    full.add_argument("--offline", type=Path, help="斷線的排程（canfl.fleet.faults.stretches）")
    full.add_argument("--deadline", type=float, nargs=2, metavar=("填空", "加知識包"), help="秒")
    full.add_argument("--minutes", type=float, default=60, help="模擬、平台各最多跑多久")
    full.add_argument("--keep-gib", type=float, default=7, help="整台機器至少要留多少記憶體")
    full.add_argument("--need-gib", type=float, default=8, help="開始以前另外要有多少")
    part = sub.add_parser("compare")
    part.add_argument("--sim", type=Path, required=True)
    part.add_argument("--platform", type=Path, required=True)
    part.add_argument("--rounds", type=int, required=True, help="比第 1 到第幾輪")
    part.set_defaults(do=only_compare)
    for p in (full, part):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.do is check and (args.offline is None) != (args.deadline is None):
        parser.error("--offline 和 --deadline 要一起給")
    if not args.do(args):
        raise SystemExit("沒過：平台跟模擬不一樣")


if __name__ == "__main__":
    main()
