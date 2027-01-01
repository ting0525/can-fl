"""4.5：從平台的事件紀錄算一場實驗花了多少時間、CPU、記憶體和流量。只列數字，不判定。

    PYTHONPATH=src python scripts/platform_report.py --server <伺服器的資料夾> \\
        --cars <每台車的紀錄，一個檔一台> --out <新的資料夾> [--offline <登記的排程>]

事件的格式在 docs/interfaces.md 第 7 節。一輪的時間＝伺服器開這一輪到平均完；
車子一輪在做什麼：下載、載入、訓練、上傳，其他時間都在等別的車。
CPU 和記憶體是整個程式從頭到尾的（啟動、讀資料、等待都算），不是只有訓練。

照排程斷線的那一種（4.4-3，``canfl.fleet.faults.stretches``）另外逐車逐輪對帳：排程說這台車這一輪
該做什麼，伺服器和車子兩邊的紀錄就要是什麼。``--offline``：這一場要用的排程，跟紀錄裡的不一樣就停。
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from canfl import events
from canfl.fleet import faults

MIB, BATCH = 2**20, 32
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


def read_plan(server) -> dict | None:
    """照輪次一段一段斷線的排程；沒有斷線，或是另一種排程，就是 None。"""
    for e in only(server, "fault_plan"):
        if "cut" in e:
            return faults.by_upload(e)
    return None


def incomplete(server, config, plan=None) -> list[int]:
    """設定裡的每一輪都要剛好平均一次，該在的每台車這一輪的更新各算一筆。回傳做不到的輪次。"""
    found = Counter(e["round"] for e in only(server, "aggregate"))
    want = faults.arrived(plan) if plan else [config["cars"]] * config["rounds"]
    full = {
        e["round"]
        for e in only(server, "aggregate")
        if sorted(e["cars"]) == sorted(want[e["round"]])
        and e["base_rounds"] == [e["round"]] * len(e["cars"])
    }
    return [r for r in all_rounds(config) if found[r] != 1 or r not in full]


def missing_records(server, cars, config, plan=None) -> list[str]:
    """設定裡的車和伺服器，誰的紀錄不完整：該有的訓練和上傳、正常結束、用量，少一樣就算。"""
    every, missing = set(all_rounds(config)), []
    work = faults.work(plan) if plan else dict.fromkeys(config["cars"], (set(), set()))
    if not (only(server, "run_end") and only(server, "usage")):
        missing.append("server")
    for car in config["cars"]:
        rows, (lost, away) = cars.get(car, []), work[car]
        trained = {e["round"] for e in only(rows, "train_done") if not e["abandoned"]}
        # 收下了沒有，看伺服器。回覆不見的那一份，車子再送會聽到「重複」、「結束了」，或自己丟掉
        mine = [e for e in only(server, "update") if e.get("car") == car and e["accepted"]]
        sent = {e["base_round"] for e in mine}
        tried = {e["round"] for e in rows if e["event"] in ("upload", "upload_given_up")}
        right = trained == every - away and sent == every - away - lost and sent <= tried
        if not (right and only(rows, "end") and only(rows, "usage")):
            missing.append(car)
    return missing


def check_car(car, server, rows, config, held, plan, pack) -> dict:
    """一台車的帳。``wrong``：對不起來的事，空的才算對。其他只列出來：沒送到的更新最後是誰丟掉的、
    連回來多久裝好新模型、哪幾輪離線可是車子剛好一次都沒有試著連。``pack``：知識包的編號或 None。"""
    lost, away = faults.work(plan)[car]
    version = {e["round"]: e["version"] for e in only(server, "round_start")}
    opened = {e["round"]: e["mono"] for e in only(server, "round_start")}
    final = [e["new_version"] for e in only(server, "aggregate") if e["new_version"] is not None]
    ended = min((e["mono"] for e in only(server, "run_end")), default=math.inf)
    cut = {e["round"]: e.get("at") for e in only(server, "fault") if e["car"] == car}
    given_up = {e["round"] for e in only(rows, "upload_given_up")}
    installed = [(e["mono"], e["to_version"]) for e in only(rows, "model_switch")]
    packs = [e["mono"] for e in only(rows, "pack") if e["id"] == pack]
    trained, sent, counted = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in only(rows, "train_done"):
        trained[e["round"]].append(e)
    for e in only(server, "update"):
        if e.get("car") == car:
            sent[e["base_round"]].append(e)
    for e in only(server, "aggregate"):
        for who, base in zip(e["cars"], e["base_rounds"], strict=True):
            if who == car:
                counted[base].append(e["round"])
    windows = math.ceil(config["share"] * held / BATCH) * BATCH
    wrong, unseen, stale, back = [], [], Counter(), []

    def must(right, r, text):
        if not right:
            wrong.append(f"{car} 第 {r + 1} 輪：{text}")

    def on_board(t):
        """這個時候車上裝的是第幾版。"""
        return next((v for mono, v in reversed(installed) if mono <= t), None)

    def round_at(t):
        """這個時候伺服器在第幾輪；還沒開始是 None，結束以後是「end」。"""
        begun = [r for r, mono in opened.items() if mono <= t]
        return "end" if t >= ended else max(begun, default=None)

    def whole(r):
        """從這一輪的模型開始、練滿一次；該加知識包的輪次真的有練到。模型和知識包都是先裝好才練。"""
        if len(trained[r]) != 1 or trained[r][0]["abandoned"]:
            return False
        e, scores = trained[r][0], pack is not None and r >= config["scores_from"]
        begun = e["mono"] - e["train_s"]
        found = (e["base_version"], e["n_trained"], e["done"], "fm_score_msg" in e["loss"])
        ready = on_board(begun) == version.get(r) and (
            not scores or min(packs, default=begun + 1) <= begun
        )
        return ready and found == (version.get(r), windows, 1.0, scores)

    for r in all_rounds(config):
        taken = [e["round"] for e in sent[r] if e["accepted"]]
        if r in away:
            must(not trained[r] and not sent[r], r, "離線的輪次還有訓練或上傳")
            must(cut.get(r) != "upload", r, "整輪離線，卻是上傳的時候才斷")
            unseen += [] if r in cut else [r + 1]
        else:
            must(whole(r), r, "沒有從這一輪的模型（和知識包）練滿一次")
        if r in lost:
            must(cut.get(r) == "upload", r, "不是在第一次上傳的時候斷的")
            refused = {e["reason"] for e in sent[r]} & {"stale", "finished"}
            fate = "server" if refused else "car" if r in given_up else None
            must(fate, r, "沒送到的那一份更新不知道去哪裡了")
            stale.update([fate] if fate else [])
        if r in lost or r in away:
            must(not taken and not counted[r], r, "斷線的輪次有更新被算進去")
            continue
        must(taken == counted[r] == [r], r, "這一輪的更新沒有剛好算一次")
        must(r not in cut, r, "排程說在線，可是連線被擋掉")
        if r in opened and (r - 1 in lost or r - 1 in away):
            until = opened.get(r + 1, ended)
            back.append(came_back(rows, r, opened[r], until, version[r], on_board(opened[r])))
    # 連得上的輪次各裝那一輪的版本，最後裝最後一版；離線的時候不能多裝
    due = [version[r] for r in all_rounds(config) if r in version and r not in away] + final[-1:]
    due = [v for i, v in enumerate(due) if i == 0 or v != due[i - 1]]
    if [v for _, v in installed] != due:
        wrong.append(f"{car}：裝過的版本是 {[v for _, v in installed]}，照排程應該是 {due}")
    for mono, v in installed:
        r = round_at(mono)
        if r in away or (r in version and v != version[r]) or (r == "end" and final[-1:] != [v]):
            when = "結束以後" if r == "end" else f"第 {r + 1} 輪"
            wrong.append(f"{car}：{when}裝了第 {v} 版，那時候不該拿到它")
    last = [e["version"] for e in only(rows, "end")]
    if last != final[-1:]:
        wrong.append(f"{car}：結束時是第 {last} 版，伺服器最後是第 {final[-1:]} 版")
    counts = {"online": len(all_rounds(config)) - len(lost) - len(away)}
    counts |= {"lost": len(lost), "away": len(away), "unseen": unseen}
    return counts | {"wrong": wrong, "stale": dict(stale), "back": back}


def came_back(rows, r, opened, until, version, before) -> dict:
    """連回來的那一輪，多久裝好這一輪的模型。``since_open_s``：從線路通了（這一輪開始）算，包含等下一次
    心跳；``since_contact_s``：從第一次連上算。離線的時候沒有新版本，就是 ``already``。"""
    if before == version:
        return {"round": r + 1, "already": True}
    now = [e for e in rows if opened <= e["mono"] < until]  # 只看這一輪裡面的
    done = [e["mono"] for e in only(now, "model_switch") if e["to_version"] == version][:1]
    contact = [e["mono"] for e in only(now, "reconnect") if done and e["mono"] <= done[0]]
    row = {"round": r + 1, "already": False}
    if done:
        row["since_open_s"] = round(done[0] - opened, 2)
    if done and contact:
        row["since_contact_s"] = round(done[0] - contact[0], 2)
    return row


def ledger(server, cars, plan) -> dict:
    """照排程斷線的那一場，每一台車的帳。全部的 ``wrong`` 都是空的，才算對得起來。"""
    start = only(server, "run_start")[0]
    config, held, pack = start["config"], start["held"], (start["pack"] or {}).get("id")
    return {
        car: check_car(car, server, cars.get(car, []), config, held[car], plan, pack)
        for car in config["cars"]
    }


def car_table(rows, with_pack, batch=BATCH) -> dict:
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


def report(server_folder: Path, car_files, offline=None) -> dict:
    server = events.read(server_folder / "coordinator.jsonl")
    cars = {}
    for path in sorted(car_files):
        rows = events.read(path)
        cars[rows[0]["src"]] = rows
    config = only(server, "run_start")[0]["config"]
    seconds, with_pack = rounds(server)
    plan = read_plan(server)
    if offline is not None and any((plan or {}).get(k) != v for k, v in offline.items()):
        raise SystemExit("停止：這一場用的不是給的那一份斷線排程，或根本沒有斷線")
    if plan:  # 沒有人交的那一輪看不出有沒有加知識包，照設定分
        with_pack = {r for r in all_rounds(config) if with_pack and r >= config["scores_from"]}
    everything = [*server, *(e for rows in cars.values() for e in rows)]
    counts = Counter(e["event"] for e in everything if e["event"] in ODD)
    refused = Counter(e["reason"] for e in only(server, "update") if not e["accepted"])
    end = only(server, "run_end")
    return {
        "rounds": len(seconds),
        "finished": end[-1]["reason"] if end else None,
        "incomplete_rounds": incomplete(server, config, plan),
        "missing_records": missing_records(server, cars, config, plan),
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
    } | ({"ledger": ledger(server, cars, plan)} if plan else {})


def problems(result) -> list[str]:
    """斷線那一場沒有過的地方，空的才算過（4.4-3 平台的第 1～3 條；權重由 platform_check 比）。"""
    out = [] if result["finished"] == "rounds" else [f"結束原因是 {result['finished']}"]
    out += [f"第 {r + 1} 輪算進去的更新跟排程不一樣" for r in result["incomplete_rounds"]]
    out += [f"{who} 的紀錄不完整" for who in result["missing_records"]]
    return out + [x for row in result["ledger"].values() for x in row["wrong"]]


def ledger_text(result) -> list[str]:
    """一台車一列，最後是對不起來的事。"""
    lines = ["", "## 斷線的帳（照排程，逐車逐輪）", ""]
    lines.append("「舊更新」：練了沒送到的那幾份，最後是伺服器拒收，還是車子自己丟掉。")
    lines.append("「多久裝好」：連回來的那一輪，從線路通了到裝好最新的模型，最長的一次（括號是從")
    lines.append("第一次心跳通了算起）。這是同一台主機，不是路上的時間。")
    lines += ["", "| 車 | 算進去 | 練了沒送到 | 離線 0 步 | 舊更新 | 連回來 | 多久裝好 |"]
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for car, row in result["ledger"].items():
        who = "伺服器 {}、車子 {}".format(*(row["stale"].get(k, 0) for k in ("server", "car")))
        times = [
            max((x[k] for x in row["back"] if k in x), default=None)
            for k in ("since_open_s", "since_contact_s")
        ]
        long = "—" if None in times else "{:.1f} 秒（{:.1f}）".format(*times)
        cells = (car, row["online"], row["lost"], row["away"], who, f"{len(row['back'])} 次", long)
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    unseen = {car: row["unseen"] for car, row in result["ledger"].items() if row["unseen"]}
    lines += ["", f"離線、但那一輪車子一次都沒有試著連的：{unseen or '沒有'}"]
    wrong = problems(result)
    lines += ["", f"**{'沒過，帳對不起來' if wrong else '過：跑完，帳對得起來'}**"]
    return lines + [f"- {x}" for x in wrong]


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
    planned = "ledger" in result
    lines += [f"{'斷線造成的' if planned else '不該有的'}事件：{result['odd_events'] or '沒有'}"]
    lines += [f"沒有收下的更新：{result['refused_updates'] or '沒有'}"]
    lines += ledger_text(result) if planned else []
    return "\n".join([*lines, ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--cars", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", type=Path, help="這一場要用的斷線排程")
    args = parser.parse_args(argv)
    plan = json.loads(args.offline.read_text(encoding="utf-8")) if args.offline else None
    result = report(args.server, args.cars, plan)
    args.out.mkdir(parents=True)
    content = json.dumps(result, ensure_ascii=False, indent=2)
    (args.out / "result.json").write_text(content, encoding="utf-8")
    (args.out / "README.md").write_text(text(result), encoding="utf-8")
    print(text(result), flush=True)
    if "ledger" in result and problems(result):
        raise SystemExit("沒過：斷線的帳對不起來")


if __name__ == "__main__":
    main()
