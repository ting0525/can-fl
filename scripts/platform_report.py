"""4.5：從平台的事件紀錄算一場實驗花了多少時間、CPU、記憶體和流量。只列數字，不判定。

    PYTHONPATH=src python scripts/platform_report.py --server <伺服器的資料夾> \\
        --cars <每台車的紀錄，一個檔一台> --out <新的資料夾>

事件的格式在 docs/interfaces.md 第 7 節。一輪的時間＝伺服器開這一輪到平均完；
車子一輪在做什麼：下載、載入、訓練、上傳，其他時間都在等別的車。
CPU 和記憶體是整個程式從頭到尾的（啟動、讀資料、等待都算），不是只有訓練。
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from canfl import events

MIB = 2**20
ODD = ("car_offline", "reconnect", "alert", "fault")  # 平常不該有的事件


def summary(values) -> dict | None:
    """平均、最短、最長、第 95 百分位；沒有值就是 None。"""
    v = np.asarray(list(values), float)
    if not v.size:
        return None
    numbers = {"mean": v.mean(), "min": v.min(), "p95": np.percentile(v, 95), "max": v.max()}
    return {k: round(float(x), 3) for k, x in numbers.items()} | {"n": int(v.size)}


def only(rows, name):
    return [e for e in rows if e["event"] == name]


def used_up(rows) -> dict | None:
    """程式結束時記的那一筆；在容器裡另外有整個容器的（``pod_``）。"""
    for e in only(rows, "usage"):
        return {k: round(v, 1) for k, v in e.items() if k.endswith(("_s", "_mib"))}
    return None


def rounds(server) -> dict:
    """{輪次: 秒}，和哪些輪次加了知識包的分數。"""
    start = {e["round"]: e["t"] for e in only(server, "round_start")}
    end = {e["round"]: e["t"] for e in only(server, "aggregate")}
    with_pack = {
        e["base_round"] for e in only(server, "update") if "fm_score_msg" in (e.get("loss") or {})
    }
    return {r: end[r] - start[r] for r in sorted(end)}, with_pack


def all_rounds(config):
    return range(config["first_round"], config["rounds"])


def incomplete(server, config) -> list[int]:
    """設定裡的每一輪都要剛好平均一次，每台車這一輪的更新各算一筆。回傳做不到的輪次。"""
    found = Counter(e["round"] for e in only(server, "aggregate"))
    full = {
        e["round"]
        for e in only(server, "aggregate")
        if sorted(e["cars"]) == sorted(config["cars"])
        and e["base_rounds"] == [e["round"]] * len(config["cars"])
    }
    return [r for r in all_rounds(config) if found[r] != 1 or r not in full]


def missing_records(server, cars, config) -> list[str]:
    """設定裡的車和伺服器，誰的紀錄不完整：每一輪的訓練和上傳、正常結束、用量，少一樣就算。"""
    every, missing = set(all_rounds(config)), []
    if not (only(server, "run_end") and only(server, "usage")):
        missing.append("server")
    for car in config["cars"]:
        rows = cars.get(car, [])
        trained = {e["round"] for e in only(rows, "train_done") if not e["abandoned"]}
        sent = {e["round"] for e in only(rows, "upload") if e["accepted"]}
        if not (trained == sent == every and only(rows, "end") and only(rows, "usage")):
            missing.append(car)
    return missing


def car_table(rows, with_pack, batch=32) -> dict:
    done = [e for e in only(rows, "train_done") if not e["abandoned"]]
    out = {}
    for name, mine in (
        ("fill", [e for e in done if e["round"] not in with_pack]),
        ("pack", [e for e in done if e["round"] in with_pack]),
    ):
        steps = sum(e["n_trained"] for e in mine) / batch
        out[name] = {
            "train_s": summary(e["train_s"] for e in mine),
            "s_per_step": round(sum(e["train_s"] for e in mine) / steps, 4) if steps else None,
        }
    switches = only(rows, "model_switch")
    out["download_s"] = summary(e["download_s"] for e in switches)
    out["load_s"] = summary(e["load_s"] for e in switches)
    out["upload_s"] = summary(e["upload_s"] for e in only(rows, "upload"))
    out["usage"] = used_up(rows)
    return out


def traffic(server_folder: Path, server, cars) -> dict:
    """每台車上傳、下載的檔案有多少 MiB，不含 HTTP 和網路本身的開銷。"""
    up, down = defaultdict(int), defaultdict(int)
    for e in only(server, "update"):
        up[e.get("car")] += e.get("bytes") or 0
    sizes = {int(p.stem[1:]): p.stat().st_size for p in (server_folder / "models").glob("v*.npz")}
    for car, rows in cars.items():
        down[car] = sum(sizes[e["to_version"]] for e in only(rows, "model_switch"))
        down[car] += sum(e["bytes"] for e in only(rows, "pack"))
    return {c: {"up_mib": round(up[c] / MIB, 1), "down_mib": round(down[c] / MIB, 1)} for c in cars}


def report(server_folder: Path, car_files) -> dict:
    server = events.read(server_folder / "coordinator.jsonl")
    cars = {}
    for path in sorted(car_files):
        rows = events.read(path)
        cars[rows[0]["src"]] = rows
    config = only(server, "run_start")[0]["config"]
    seconds, with_pack = rounds(server)
    everything = [*server, *(e for rows in cars.values() for e in rows)]
    counts = Counter(e["event"] for e in everything if e["event"] in ODD)
    refused = Counter(e["reason"] for e in only(server, "update") if not e["accepted"])
    end = only(server, "run_end")
    return {
        "rounds": len(seconds),
        "finished": end[-1]["reason"] if end else None,
        "incomplete_rounds": incomplete(server, config),
        "missing_records": missing_records(server, cars, config),
        "total_s": round(server[-1]["t"] - only(server, "round_start")[0]["t"], 1),
        "seconds_of_every_round": {r: round(s, 2) for r, s in seconds.items()},
        "round_s": {
            "fill": summary(s for r, s in seconds.items() if r not in with_pack),
            "pack": summary(s for r, s in seconds.items() if r in with_pack),
        },
        "cars": {car: car_table(rows, with_pack) for car, rows in cars.items()},
        "traffic": traffic(server_folder, server, cars),
        "server_usage": used_up(server),
        "odd_events": dict(counts),
        "refused_updates": dict(refused),
    }


def text(result) -> str:
    def mean(value):
        return "—" if value is None else f"{value['mean']:.1f}"

    lines = ["# 平台這一場用了多少", "", f"{result['rounds']} 輪，結束原因：{result['finished']}"]
    lines += ["", "| | 只填空的輪次 | 加知識包的輪次 |", "|---|---:|---:|"]
    fill, pack = result["round_s"]["fill"], result["round_s"]["pack"]
    lines.append(f"| 一輪幾秒（平均） | {mean(fill)} | {mean(pack)} |")
    lines += ["", "上傳是更新的檔，下載是模型和知識包的檔，不含 HTTP 和網路本身的開銷。", ""]
    lines += ["| 車 | 一步幾秒（填空／加知識包） | 上傳 MiB | 下載 MiB | CPU 秒 | 記憶體 MiB |"]
    lines.append("|---|---|---:|---:|---:|---:|")
    for car, row in result["cars"].items():
        step = "／".join(str(row[k]["s_per_step"]) for k in ("fill", "pack"))
        flow, used = result["traffic"][car], row["usage"] or {}
        cells = (car, step, flow["up_mib"], flow["down_mib"])
        cells += (used.get("cpu_s", "—"), used.get("max_rss_mib", "—"))
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", f"沒有把每台車都算進去的輪次：{result['incomplete_rounds'] or '沒有'}"]
    lines += [f"紀錄不完整的程式：{result['missing_records'] or '沒有'}"]
    lines += [f"不該有的事件：{result['odd_events'] or '沒有'}"]
    lines += [f"沒有收下的更新：{result['refused_updates'] or '沒有'}", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--cars", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(args.server, args.cars)
    args.out.mkdir(parents=True)
    content = json.dumps(result, ensure_ascii=False, indent=2)
    (args.out / "result.json").write_text(content, encoding="utf-8")
    (args.out / "README.md").write_text(text(result), encoding="utf-8")
    print(text(result), flush=True)


if __name__ == "__main__":
    main()
