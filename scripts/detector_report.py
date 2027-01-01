"""5.4：偵測的紀錄 → 每個時段等多久、排了幾窗、漏了幾窗，和算不算即時。

    PYTHONPATH=src python scripts/detector_report.py --detector <偵測的輸出> \\
        [--car <同一台車、同一場訓練的紀錄>] --out <新資料夾>

「等多久」＝一窗最後一則訊息到了，到判斷完，換模型的時間也算。時段照這一窗到的時間分：訓練中、校準中、
其他。只看兩個分數都有算的窗；還沒練過知識包的版本另外列，不拿來判。

算即時要全部都過：漏 0 窗；99% 的窗在 ``--limit-ms`` 以內判斷完（漏掉的算沒有；給了 ``--car``
的話，訓練中和校準中要各自做到，而且兩段都要真的有窗）；判斷一窗平均比一窗的車流快。
"""

import argparse
import json
from pathlib import Path

import numpy as np

from canfl import events
from canfl.student import data

PHASES = {"train": "訓練中", "calibrate": "校準中", "other": "其他"}


def within(times, rows, seconds):
    """每個時間有沒有落在某一段裡：每一筆紀錄寫在那一段結束的時候。"""
    inside = np.zeros(len(times), bool)
    for e in rows:
        inside |= (times >= e["mono"] - e[seconds]) & (times <= e["mono"])
    return inside


def summary(rows, limit_ms) -> dict:
    lost = np.isnan(rows["end"])
    out = {"windows": len(rows), "lost": int(lost.sum()), "alarms": int(rows["alarm"].sum())}
    if not lost.all():
        wait = (rows["end"] - rows["due"])[~lost] * 1000
        out |= {
            k: float(np.percentile(wait, q)) for k, q in (("p50", 50), ("p95", 95), ("p99", 99))
        }
        out |= {"max": float(wait.max()), "in_time": float((wait <= limit_ms).sum() / len(rows))}
        out["work_mean"] = float((rows["end"] - rows["begin"])[~lost].mean() * 1000)
    return out


def phases(about, rows, car_log: Path | None):
    """每一窗在哪一個時段。紀錄要是同一台車、同一場的：交出去的每一版都要對得上。"""
    when, log = about["start"] + rows["due"], events.read(car_log) if car_log else []
    handed = [e for e in log if e["event"] == "calibrated"]
    used = {about["first"]["version"], *(s["version"] for s in about["swaps"])}
    if log and (log[0]["src"] != about["car"] or not used <= {e["version"] for e in handed}):
        raise SystemExit(f"停止：{car_log} 不是這台車這一場的紀錄")
    training = within(when, [e for e in log if e["event"] == "train_done"], "train_s")
    return np.where(
        within(when, handed, "seconds"), "calibrate", np.where(training, "train", "other")
    )


def report(folder: Path, car_log: Path | None, limit_ms: float) -> dict:
    about = json.loads((folder / "detector.json").read_text(encoding="utf-8"))
    rows = np.load(folder / "windows.npz")["rows"]
    if not len(rows) or not np.array_equal(rows["window"], np.arange(len(rows))):
        raise SystemExit("停止：有的窗沒有記到，或記了兩次")
    phase = phases(about, rows, car_log)
    head = {s["version"]: s["head"] for s in (about["first"], *about["swaps"])}
    full = np.array([head[v] for v in rows["version"].tolist()], bool)
    parts = {p: summary(rows[full & (phase == p)], limit_ms) for p in PHASES}
    parts["all"] = summary(rows[full], limit_ms)
    period_ms = float(np.diff(rows["due"][full]).mean() * 1000) if full.sum() > 1 else None
    judged = ("train", "calibrate") if car_log else ("all",)
    checks = {"漏 0 窗": parts["all"]["windows"] > 0 and parts["all"]["lost"] == 0}
    for p in judged:
        name = (PHASES | {"all": "全部"})[p]
        checks[f"{name}：99% 的窗在 {limit_ms:g} 毫秒以內"] = parts[p].get("in_time", 0) >= 0.99
    work = parts["all"].get("work_mean")
    checks["判斷一窗平均比一窗的車流快"] = bool(work and period_ms and work < period_ms)
    # 輪到一窗的時候，連它自己有幾窗已經到了、還沒開始判斷
    waiting = np.searchsorted(rows["due"], rows["begin"], side="right") - np.arange(len(rows))
    return {
        "car": about["car"],
        "real_time": all(checks.values()),
        "checks": checks,
        "period_ms": period_ms,
        "most_waiting": int(waiting.max()),
        "phases": parts,
        "fill_only": summary(rows[~full], limit_ms),
        "new_models": about["swaps"],
        "joints": about["joints"],
        "cores": about["cores"],
        "usage": about["usage"],
    }


def text(result) -> str:
    lines = [f"# {result['car']}：{'達到即時' if result['real_time'] else '沒有達到即時'}", ""]
    lines += [f"- {k}：{'過' if v else '沒過'}" for k, v in result["checks"].items()]
    period = f"{result['period_ms']:.1f}" if result["period_ms"] else "—"
    lines += [
        "",
        f"一窗的車流平均 {period} 毫秒。最多同時有 {result['most_waiting']} 窗還沒開始判斷",
    ]
    lines[-1] += f"（1＝沒有排隊）。換了 {len(result['new_models'])} 次模型。"
    lines += ["", "| 時段 | 窗 | 漏掉 | 中位 | 95% | 99% | 最久 | 來得及的比例 | 判斷一窗平均 |"]
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, name in (PHASES | {"all": "全部"}).items():
        r = result["phases"][key]
        cells = [f"{r[k]:.1f}" if k in r else "—" for k in ("p50", "p95", "p99", "max")]
        cells += [f"{100 * r['in_time']:.2f}%", f"{r['work_mean']:.1f}"] if "in_time" in r else "——"
        lines.append("| " + " | ".join([name, f"{r['windows']:,}", str(r["lost"]), *cells]) + " |")
    lines += ["", "等多久的單位是毫秒，從一窗最後一則訊息到了開始算，到判斷完。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--car", type=Path)
    parser.add_argument("--limit-ms", type=float, default=106)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(args.detector, args.car, args.limit_ms)
    args.out.mkdir(parents=True)
    data.write_json(args.out / "result.json", result)
    (args.out / "README.md").write_text(text(result), encoding="utf-8")
    print(text(result), flush=True)


if __name__ == "__main__":
    main()
