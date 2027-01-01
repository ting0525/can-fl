"""5.2：在 K8s 上跑一場，看著它跑完，記下每個 Pod 的狀態。

    KUBECONFIG=<檔> PYTHONPATH=src python scripts/k8s_run.py --out <canfl.fleet.k8s 做好的資料夾>

等全部到齊的規則下，少一台車，伺服器會一直等。所以有一個 Pod 失敗、重開、不見、太久起不來，
整台機器的記憶體不夠，或超過時間，就把整場停掉。不管有沒有跑完，都會留下每個 Pod 的狀態和印出來
的字，再刪掉 K8s 的物件；模型和紀錄在 ``<out>`` 裡，不會被刪。

``<out>/pods.json``：每個 Pod 的 UID、映像、節點、開始和結束時間、結束碼、重開幾次、為什麼起不來。
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import yaml

from canfl.events import memory_left

START_S = 300  # 這麼久還起不來、或叢集這麼久沒有回答，就停（映像要先放進叢集）


def run_kubectl(*words, check=True) -> str:
    """kubectl 印出來的字。``check=False``：失敗或沒有回答，就當成空的。"""
    line = ["kubectl", *words]
    try:
        done = subprocess.run(line, check=check, stdout=subprocess.PIPE, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        if check:
            raise
        return ""
    return done.stdout


def pod_state(pod) -> dict:
    status = pod["status"]
    (box,) = status.get("containerStatuses") or [{}]
    ended = box.get("state", {}).get("terminated") or {}
    waiting = box.get("state", {}).get("waiting") or {}  # 例如映像找不到
    not_yet = [c.get("message") for c in status.get("conditions", []) if c["status"] == "False"]
    return {
        "program": pod["metadata"]["labels"]["program"],
        "uid": pod["metadata"]["uid"],
        "name": pod["metadata"]["name"],
        "node": pod["spec"].get("nodeName"),
        "image": box.get("imageID"),
        "phase": status.get("phase"),
        "restarts": box.get("restartCount", 0),
        "exit_code": ended.get("exitCode"),
        "reason": ended.get("reason") or waiting.get("reason") or status.get("reason"),
        "message": waiting.get("message") or next(filter(None, not_yet), None),
        "started": ended.get("startedAt") or status.get("startTime"),
        "finished": ended.get("finishedAt"),
    }


def fine(pod) -> bool:
    return (pod["phase"], pod["exit_code"], pod["restarts"]) == ("Succeeded", 0, 0)


def problem(now, seen, programs, seconds) -> str | None:
    """為什麼要停；還好好的就是 None。``now``：這一次問到的 Pod；``seen``：以前看過的 UID。"""
    gone = seen - {p["uid"] for p in now}
    names = [p["program"] for p in now]
    bad = [p["program"] for p in now if p["phase"] in ("Failed", "Unknown") or p["restarts"]]
    bad += [p["program"] for p in now if p["phase"] == "Succeeded" and not fine(p)]
    if bad or gone or len(set(names)) != len(names):
        return f"有 Pod 失敗、重開或不見：{bad or sorted(names)}"
    up = {p["program"] for p in now if p["phase"] in ("Running", "Succeeded")}
    if seconds > START_S and up != programs:
        return f"等了 {seconds:.0f} 秒還沒起來：{sorted(programs - up)}"
    return None


def watch(kubectl, manifest: Path, limit_s: float, keep_gib: float = 0, wait_s: float = 10):
    """跑一場。回傳 None＝六個 Pod 都正常結束；不然就是停下來的原因。"""
    objects = list(yaml.safe_load_all(manifest.read_text(encoding="utf-8")))
    jobs = [o["metadata"]["labels"] for o in objects if o["kind"] == "Job"]
    programs, select = {x["program"] for x in jobs}, f"app=can-fl,run={jobs[0]['run']}"
    if kubectl("get", "jobs,pods", "-l", select, "-o", "name").strip():
        return f"叢集裡還有上一場的東西（{select}）"
    now, start = [], time.monotonic()
    answered = start
    try:
        kubectl("create", "-f", str(manifest))  # 已經有同名的就失敗，不會接著用舊的
        while True:
            answer = kubectl("get", "pods", "-l", select, "-o", "json", check=False)
            t = time.monotonic()
            if answer:  # 叢集一時沒有回答，不要因為這樣停掉整場
                answered, seen = t, {p["uid"] for p in now}
                now = [pod_state(p) for p in json.loads(answer)["items"]]
                text = json.dumps(now, ensure_ascii=False, indent=2)
                (manifest.parent / "pods.json").write_text(text, encoding="utf-8")
                why = problem(now, seen, programs, t - start)
                if why or {p["program"] for p in now if fine(p)} == programs:
                    return why
            if t - answered > START_S:
                return f"叢集 {START_S} 秒沒有回答"
            if t - start > limit_s:
                return f"超過 {limit_s / 3600:g} 小時"
            if memory_left() < keep_gib:
                return f"整台機器的記憶體剩不到 {keep_gib} GiB"
            time.sleep(wait_s)
    finally:
        try:
            for pod in now:
                said = kubectl("logs", pod["name"], check=False)
                (manifest.parent / f"{pod['program']}.txt").write_text(said, encoding="utf-8")
        finally:  # 等到 Pod 真的不見，不然馬上再跑一場會把舊的也算進來
            line = ("-f", str(manifest), "--ignore-not-found", "--cascade=foreground")
            kubectl("delete", *line, "--wait=true")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--keep-gib", type=float, default=7, help="整台機器至少要留多少記憶體")
    args = parser.parse_args(argv)
    if (args.out / "pods.json").exists():
        raise SystemExit(f"停止：{args.out} 已經跑過，不覆蓋")
    why = watch(run_kubectl, args.out / "k8s.yaml", args.hours * 3600, args.keep_gib)
    if why:
        raise SystemExit(f"停止：{why}")
    print("每個 Pod 都正常結束", flush=True)


if __name__ == "__main__":
    main()
