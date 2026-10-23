"""現場重跑幾項訓練給老師看：進度和結果印在 terminal，最後跟之前報告的數字並排比。

用法（主機一 WSL 的 ~/can-fl）：
    uv run python -m canfl.demo                    老師＋學生＋蒸餾，約 18 分鐘
    uv run python -m canfl.demo --only student     只跑某幾段：teacher、student、distill（逗號分開）
    uv run python -m canfl.demo --finetune lora    另外微調 MOMENT 一次（lora 或 full，約 25 分鐘）
    uv run python -m canfl.demo --list             只列出會跑什麼、大概多久

- 老師：MOMENT 現場把公開、測試窗口轉成特徵（GPU），訓練 S7 線性探測（只用訊息數 vs MOMENT）
  和 S7b 的 T2，各看沒看過的 gear、RPM；再用 T2 做知識包（軟標籤）。
- 學生：S8 的 LSTM，本地資料 100% 和 1%，加上沒看過 gear；量推論時間。
- 蒸餾：S12 的 local／hard／kd，本地資料 1%，加上 100% 時沒看過 gear。老師段有跑就用現場做的
  知識包，沒跑就用 S11 存好的。

設定跟原本的步驟一樣（切分、超參數、亂數種子），數字應該跟報告一樣或只差一點點（GPU 浮點運算）。
結果只寫進 ~/data/can-fl/demo-runs/<時間>/，不動 outputs、features、knowledge、checkpoints。
"""

import argparse
import json
import os
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from rich.text import Text

from canfl.data.preprocess import CLASSES, DATA, _git_commit, load_processed
from canfl.data.split import load_split
from canfl.distill.pack import NAME, build_pack, load_pack, save_pack, soft_stats
from canfl.distill.s12 import make_fit
from canfl.results import Results, headline, log
from canfl.show import FEAT, table
from canfl.student.data import eval_windows, gather, pooled_local
from canfl.student.model import StudentLSTM, input_stats
from canfl.student.train import StudentHead, cpu_latency, fit_student
from canfl.teacher.explore import CHANNEL_GRID, timed
from canfl.teacher.heads import ChannelHead, fit_cv
from canfl.teacher.probe import (
    count_features,
    run_main,
    run_x1,
    score_held,
    score_task,
    windows_with_groups,
)

STAGES = {
    "teacher": ("老師：MOMENT 抽特徵、S7 線性探測、T2、知識包", 14),
    "student": ("學生：S8 的 LSTM（100%、1%、沒看過 gear）", 1),
    "distill": ("蒸餾：S12 的 local／hard／kd（1%、沒看過 gear）", 3),
}
FINETUNE = {"lora": ("LoRA 微調 MOMENT，二分類", 25, 5.0), "full": ("全參數微調 MOMENT", 26, 8.5)}
HELD = ("gear", "rpm")  # 只用訊息數抓不到、MOMENT 抓得到的兩種（S7 X1）
TEACHER_GIB = 4.0  # MOMENT 推論批次 16 約 3.2 GiB（S6、D19）
SAME = 0.002  # 跟報告差這麼多以內算一樣


def dig(d: dict | None, path: tuple):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def ancestors() -> set[int]:
    """自己和所有上層行程。用 host1_job.sh 啟動時，它的 pid 檔指的就是上層行程。"""
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])  # 「pid (名稱) 狀態 上層pid …」
    return pids


def busy_jobs() -> list[str]:
    """主機一用 scripts/host1_job.sh 啟動、還在跑的其他工作。"""
    names, mine = [], ancestors()
    for p in sorted((Path.home() / "logs").glob("*.pid")):
        try:
            pid = int(p.read_text().strip())
            os.kill(pid, 0)
        except (ValueError, ProcessLookupError, PermissionError):
            continue
        if pid not in mine:
            names.append(p.stem)
    return names


def context(seed: int) -> dict:
    meta, counts, injected = load_processed(DATA / "processed" / "car-hacking-10ms")
    blocks = load_split(DATA / "processed" / "car-hacking-10ms" / f"split-seed{seed}.json")
    attacks = [s["attack"] for s in meta["segments"]]
    store = {}
    for part in ("public", "test"):
        starts, y, groups = windows_with_groups(blocks, part, injected, attacks)
        store[part] = {"meta": (starts, y, groups), "c": count_features(counts, starts)}
    # 學生看老師窗口的最後 64 格（D17），標準化用全部公開資料（跟 S8、S12 一樣）
    pub_starts, y_pub = eval_windows(blocks, injected, attacks, "public")
    test_starts, y_test = eval_windows(blocks, injected, attacks, "test")
    x_pub = gather(counts, pub_starts)
    return {
        "seed": seed,
        "counts": counts,
        "injected": injected,
        "blocks": blocks,
        "attacks": attacks,
        "store": store,
        "x_pub": x_pub,
        "y_pub": y_pub,
        "x_test": gather(counts, test_starts),
        "y_test": y_test,
        "stats": input_stats(x_pub),
    }


def local_data(ctx: dict, setting: str, fraction: float) -> tuple:
    starts, y, cars = pooled_local(
        ctx["blocks"], ctx["injected"], ctx["attacks"], setting, fraction
    )
    return gather(ctx["counts"], starts), y, cars


def run_teacher(ctx: dict, res: Results, out: Path) -> dict:
    """回傳現場做的知識包 {None: 全部攻擊, "gear": 拿掉 gear}，給蒸餾用。"""
    from canfl.teacher.moment import encode_both, encode_windows, load_moment

    store, counts = ctx["store"], ctx["counts"]
    n_channels = counts.shape[1]
    log("載入 MOMENT-1-large（本體不動，只拿來把窗口轉成特徵）")
    model = load_moment()
    for part, name in (("public", "公開"), ("test", "測試")):
        starts = store[part]["meta"][0]
        log(f"MOMENT：{name}資料 {len(starts):,} 個窗口（512 格 × {n_channels} 通道）轉成特徵")
        t0 = time.perf_counter()
        feats = encode_windows(model, counts, starts, encode_both)
        d = feats.shape[1] // (2 + n_channels)
        store[part]["m"] = feats[:, : 2 * d]
        # S7 存特徵時每個通道的部分存成 float16，這裡照做，T2 的數字才對得上
        store[part]["pc"] = feats[:, 2 * d :].astype(np.float16).astype(np.float32)
        log(f"  完成，{time.perf_counter() - t0:.0f} 秒，每個窗口 {feats.shape[1]:,} 個數字")
    del model
    torch.cuda.empty_cache()

    for feature in ("F0", "F2"):
        r = run_main("A", feature, store)
        res.put("teacher", f"A-{feature}", r)
        log(f"S7 線性探測 {feature}（{FEAT[feature]}）：{headline(r)}，C={r['C']}，{r['fit_s']} 秒")
    for held in HELD:
        for feature in ("F0", "F2"):
            r = run_x1(feature, held, store)
            res.put("teacher", f"{feature}-x1-{held}", r)
            log(f"S7 {feature} 訓練時拿掉 {held}：{headline(r)}，{r['fit_s']} 秒")

    starts, y, groups = store["public"]["meta"]
    y_test = store["test"]["meta"][1]
    x, x_test = store["public"]["pc"], store["test"]["pc"]

    def fit(x, t, g, n):
        return fit_cv(lambda **p: ChannelHead(n, n_channels=n_channels, **p), CHANNEL_GRID, x, t, g)

    r = timed(score_task, "A", x, x_test, y, groups, y_test, fit)
    res.put("teacher", "T2-A", r)
    log(f"T2 每個通道共用分類頭：{headline(r)}，挑到 {r['chosen']}，{r['fit_s']} 秒")
    for held in HELD:
        r = timed(score_held, held, x, x_test, y, groups, y_test, fit)
        res.put("teacher", f"T2-x1-{held}", r)
        log(f"T2 訓練時拿掉 {held}：{headline(r)}，{r['fit_s']} 秒")

    packs = {}
    for held in (None, "gear"):
        key = "main" if held is None else f"x1-{held}"
        t0 = time.perf_counter()
        pack, chosen, _, _ = build_pack(counts, starts, y, groups, x, held)
        meta = {"teacher": NAME, "held_out": held, "chosen": chosen, "demo": True}
        size = save_pack(out / f"{NAME}-{key}.npz", pack, meta)
        soft = soft_stats(pack["logits"], pack["label"])
        r = {"windows": len(pack["label"]), "bytes": size, "chosen": chosen, "soft_oof": soft}
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        res.put("pack", key, r)
        log(
            f"知識包 {key}：{r['windows']:,} 個窗口、{size / 2**20:.2f} MB；"
            f"老師打的軟標籤 F1 {soft['f1']}，不確定的 {soft['uncertain']:.1%}，{r['fit_s']} 秒"
        )
        packs[held] = pack
    return packs


def epoch_table(history: list[dict], chosen: int) -> Table:
    """挑幾輪印出來：前 3 輪、每 5 輪、挑中的那輪（反白）。"""
    shown = sorted({1, 2, 3, chosen, *range(5, len(history) + 1, 5)})
    t = Table.grid(padding=(0, 1))
    rows = {"輪": [], "loss": [], "驗證 F1": []}
    for e in shown:
        h = history[e - 1]
        style = "bold reverse" if e == chosen else ""
        rows["輪"].append(Text(str(e), style=style))
        rows["loss"].append(Text(f"{h['loss']:.3f}", style=style))
        rows["驗證 F1"].append(Text(f"{h['val']:.3f}", style=style))
    for name, cells in rows.items():
        t.add_row(Text(f"    {name}", style="dim"), *cells)
    return t


def run_student(ctx: dict, res: Results, console: Console, threads: int) -> None:
    """跟 S8 一樣用 CPU（S8 是 4 個執行緒），挑輪數看公開資料。"""
    seed, stats = ctx["seed"], ctx["stats"]
    x_pub, y_pub, x_test, y_test = ctx["x_pub"], ctx["y_pub"], ctx["x_test"], ctx["y_test"]
    old = torch.get_num_threads()
    torch.set_num_threads(threads)

    def fit_for(val_x, val_y):
        def fit(x, target, groups, n_classes):
            model, epoch, history = fit_student(
                x, target, n_classes, stats, (val_x, val_y), "cpu", seed
            )
            return StudentHead(model, "cpu"), {"epoch": epoch}, {"history": history}

        return fit

    try:
        for setting, fraction in (("iid", 1.0), ("iid", 0.01)):
            x, y, cars = local_data(ctx, setting, fraction)
            val_y = (y_pub != 0).astype(np.int64)
            r = timed(score_task, "A", x, x_test, y, cars, y_test, fit_for(x_pub, val_y))
            r.pop("dim")
            key = f"{setting}-{fraction:g}-A"
            res.put("student", key, r)
            epoch = r["chosen"]["epoch"]
            s = r["fit_s"]
            log(f"學生，本地資料 {fraction:.0%}（{len(y):,} 個窗口）：{headline(r)}，{s} 秒")
            console.print(epoch_table(r["cv"]["history"], epoch))
        x, y, cars = local_data(ctx, "iid", 1.0)
        keep = y_pub != CLASSES.index("gear")  # 驗證集也拿掉 gear，挑輪數時才不會偷看到
        val = (x_pub[keep], (y_pub[keep] != 0).astype(np.int64))
        r = timed(score_held, "gear", x, x_test, y, cars, y_test, fit_for(*val))
        res.put("student", "x1-gear", r)
        log(f"學生，訓練時拿掉 gear：{headline(r)}，{r['fit_s']} 秒")
        n_channels = ctx["counts"].shape[1]
        model = StudentLSTM(n_channels, 2, mean=stats[0], std=stats[1])
        lat = cpu_latency(model, n_channels)
        res.put("student", "latency", lat)
        med, p95 = lat["median_ms"], lat["p95_ms"]
        log(f"學生推論一個窗口（CPU 單執行緒）：中位數 {med} ms，p95 {p95} ms")
    finally:
        torch.set_num_threads(old)


def run_distill(ctx: dict, res: Results, packs: dict | None, device: str) -> None:
    if packs is None:
        kdir = DATA / "knowledge"
        log(f"沒有跑老師段，用 S11 存好的知識包（{kdir}）")
        packs = {
            None: load_pack(kdir / f"{NAME}-split{ctx['seed']}.npz")[0],
            "gear": load_pack(kdir / f"{NAME}-split{ctx['seed']}-x1-gear.npz")[0],
        }
    stats, x_test, y_test, seed = ctx["stats"], ctx["x_test"], ctx["y_test"], ctx["seed"]
    names = {
        "local": "只用本地",
        "hard": "本地＋公開（真實標籤）",
        "kd": "本地＋公開（老師軟標籤）",
    }
    x, y, cars = local_data(ctx, "iid", 0.01)
    for group in ("local", "hard", "kd"):
        fit = make_fit(group, packs[None], stats, device, seed)
        r = timed(score_task, "A", x, x_test, y, cars, y_test, fit)
        r.pop("dim", None)
        res.put("distill", f"iid-0.01-{group}", r)
        log(f"蒸餾，本地資料 1%，{names[group]}：{headline(r)}，{r['fit_s']} 秒")
    x, y, cars = local_data(ctx, "iid", 1.0)
    for group in ("local", "hard", "kd"):
        fit = make_fit(group, packs["gear"], stats, device, seed)
        r = timed(score_held, "gear", x, x_test, y, cars, y_test, fit)
        res.put("distill", f"iid-1-gear-{group}", r)
        log(f"蒸餾，沒看過 gear，{names[group]}：{headline(r)}，{r['fit_s']} 秒")


def run_finetune(ctx: dict, res: Results, mode: str) -> None:
    from canfl.teacher.adapt import finetune

    store = ctx["store"]
    starts, y, groups = store["public"]["meta"]
    test_starts, y_test, _ = store["test"]["meta"]

    def fit(x, t, g, n):
        return finetune(ctx["counts"], x, t, g, n, mode, log, ctx["seed"])

    log(f"{FINETUNE[mode][0]}：每一輪約 6 分鐘，共 3 輪")
    r = timed(score_task, "A", starts, test_starts, y, groups, y_test, fit)
    res.put("finetune", mode, r)
    log(f"{FINETUNE[mode][0]}：{headline(r)}，{r['fit_s'] / 60:.0f} 分鐘")


# (段落, 說明, 現場結果的位置, 報告的檔案, 報告裡的位置, 格式)
ROWS = [
    ("teacher", "S7 只用訊息數（F0）：二分類 F1", ("teacher", "A-F0", "binary", "f1"),
     "s07-results.json", ("main", "A-F0", "binary", "f1"), "f1"),
    ("teacher", "S7 MOMENT（F2）：二分類 F1", ("teacher", "A-F2", "binary", "f1"),
     "s07-results.json", ("main", "A-F2", "binary", "f1"), "f1"),
    *[
        ("teacher", f"S7 {f}：沒看過 {h}", ("teacher", f"{f}-x1-{h}", "held_out_detection"),
         "s07-results.json", ("x1", f"{f}-{h}", "held_out_detection"), "pct")
        for h in HELD for f in ("F0", "F2")
    ],
    ("teacher", "T2 通道共用頭：二分類 F1", ("teacher", "T2-A", "binary", "f1"),
     "s07b-results.json", ("t2", "F4-A", "binary", "f1"), "f1"),
    *[
        ("teacher", f"T2：沒看過 {h}", ("teacher", f"T2-x1-{h}", "held_out_detection"),
         "s07b-results.json", ("t2", f"F4-x1-{h}", "held_out_detection"), "pct")
        for h in HELD
    ],
    ("teacher", "知識包：軟標籤當二分類的 F1", ("pack", "main", "soft_oof", "f1"),
     "s11-results.json", ("packs", "main", "soft_oof", "f1"), "f1"),
    ("student", "學生，本地 100%：二分類 F1", ("student", "iid-1-A", "binary", "f1"),
     "s08-results.json", ("main", "iid-1-A", "binary", "f1"), "f1"),
    ("student", "學生，本地 1%：二分類 F1", ("student", "iid-0.01-A", "binary", "f1"),
     "s08-results.json", ("main", "iid-0.01-A", "binary", "f1"), "f1"),
    ("student", "學生：沒看過 gear", ("student", "x1-gear", "held_out_detection"),
     "s08-results.json", ("x1", "x1-gear", "held_out_detection"), "pct"),
    ("student", "學生推論時間（ms）", ("student", "latency", "median_ms"),
     "s08-results.json", ("model", "latency", "median_ms"), "ms"),
    *[
        ("distill", f"蒸餾 1%，{g}：二分類 F1", ("distill", f"iid-0.01-{g}", "binary", "f1"),
         "s12-results.json", ("main", f"iid-0.01-{g}", "binary", "f1"), "f1")
        for g in ("local", "hard", "kd")
    ],
    *[
        ("distill", f"蒸餾，{g}：沒看過 gear", ("distill", f"iid-1-gear-{g}", "held_out_detection"),
         "s12-results.json", ("x1", f"iid-1-gear-{g}", "held_out_detection"), "pct")
        for g in ("local", "hard", "kd")
    ],
    ("finetune", "LoRA 微調：二分類 F1", ("finetune", "lora", "binary", "f1"),
     "s07b-results.json", ("t6", "A", "binary", "f1"), "f1"),
    ("finetune", "全參數微調：二分類 F1", ("finetune", "full", "binary", "f1"),
     "s07b-results.json", ("t7", "A", "binary", "f1"), "f1"),
]  # fmt: skip


def fmt(v, kind: str) -> str:
    if v is None:
        return "—"
    return f"{100 * v:.1f}%" if kind == "pct" else f"{v:.3f}" if kind == "ms" else f"{v:.4f}"


def summary(live: dict) -> Table:
    """現場結果跟 outputs/ 裡報告用的數字並排。時間類的只列出來，不比。"""
    t = table(["段落", "項目", "現場跑出來", "報告裡的數字", "報告的時間", "一樣嗎"], left=2)
    names = {k: v[0].split("：")[0] for k, v in STAGES.items()} | {"finetune": "微調"}
    prev = None
    for stage, label, path, file, rpath, kind in ROWS:
        v = dig(live, path)
        if v is None:
            continue
        f = DATA / "outputs" / file
        reported = dig(json.loads(f.read_text(encoding="utf-8")), rpath) if f.exists() else None
        when = time.strftime("%m/%d %H:%M", time.localtime(f.stat().st_mtime)) if f.exists() else ""
        if kind == "ms" or reported is None:
            same = Text("（時間會隨當下負載變）" if kind == "ms" else "—", style="dim")
        elif abs(v - reported) <= SAME:
            same = Text("一樣", style="bold green")
        else:
            same = Text(f"差 {v - reported:+.4f}", style="yellow")
        t.add_row(
            names[stage] if stage != prev else "", label, fmt(v, kind), fmt(reported, kind), when,
            same,
        )  # fmt: skip
        prev = stage
    return t


def plan_table(stages: list[str], finetune: str | None) -> Table:
    t = table(["段落", "內容", "大約"], left=2)
    items = [(s, *STAGES[s]) for s in stages]
    if finetune:
        items.append(("finetune", *FINETUNE[finetune][:2]))
    for name, desc, minutes in items:
        t.add_row(name, desc, f"{minutes} 分鐘")
    t.add_row("", "合計", f"{sum(m for _, _, m in items)} 分鐘", style="bold")
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="現場重跑幾項訓練，結果印在 terminal")
    ap.add_argument("--only", default=",".join(STAGES), help="要跑的段落，逗號分開")
    ap.add_argument("--finetune", choices=FINETUNE, help="另外微調 MOMENT 一次")
    ap.add_argument("--list", action="store_true", help="只列出會跑什麼、大概多久")
    ap.add_argument("--force", action="store_true", help="有其他工作在跑或顯存不夠也照跑")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="學生用 CPU 訓練的執行緒數（S8 是 4）")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    # 第三方套件的提醒，不影響結果，展示時只是雜訊：transformers 的舊介面、momentfm 提醒分類頭
    # 要自己訓練（本來就是）、PyTorch 的 checkpoint 參數（微調時每一步都印）
    for msg in (
        "`torch.utils._pytree",
        "Only reconstruction head",
        "torch.utils.checkpoint: the use_reentrant",
    ):
        warnings.filterwarnings("ignore", message=msg)
    stages = [s for s in STAGES if s in args.only.split(",")]
    unknown = set(args.only.split(",")) - set(STAGES)
    if unknown:
        ap.error(f"不認得的段落：{', '.join(sorted(unknown))}（可以用 {', '.join(STAGES)}）")
    console = Console(highlight=False, color_system="truecolor" if sys.stdout.isatty() else None)
    console.rule("[bold]CAN-FL 現場訓練", align="left")
    console.print(plan_table(stages, args.finetune))
    if args.list:
        return 0

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "沒有 GPU"
    commit = _git_commit()
    out = DATA / "demo-runs" / time.strftime("%Y%m%d-%H%M%S")
    for k, v in (
        ("主機", socket.gethostname()),
        ("GPU", gpu),
        ("程式版本", f"git {commit}，PyTorch {torch.__version__}"),
        ("結果存到", str(out)),
    ):
        console.print(f"[bold cyan]{k}[/]  {v}")

    need = max(
        [TEACHER_GIB if "teacher" in stages else 0]
        + [FINETUNE[args.finetune][2] if args.finetune else 0]
    )
    problems = [f"還有工作在跑：{', '.join(busy_jobs())}"] if busy_jobs() else []
    if need and not torch.cuda.is_available():
        problems.append("老師段和微調要用 GPU")
    elif need:
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free < need:
            problems.append(f"GPU 只剩 {free:.1f} GiB，這次要約 {need:.1f} GiB（D19）")
    if problems and not args.force:
        for p in problems:
            console.print(f"[red]不能開始：{p}[/]")
        console.print("確定沒問題的話加 --force 照跑。")
        return 1

    t_start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    config = {"stages": stages, "finetune": args.finetune, "seed": args.seed, "git": commit}
    res = Results(out / "results.json", config)
    ctx = context(args.seed)
    packs = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for stage in stages:
        console.rule(f"[bold]{STAGES[stage][0]}", align="left")
        if stage == "teacher":
            packs = run_teacher(ctx, res, out)
        elif stage == "student":
            run_student(ctx, res, console, args.threads)
        else:
            run_distill(ctx, res, packs, device)
    if args.finetune:
        console.rule(f"[bold]{FINETUNE[args.finetune][0]}", align="left")
        run_finetune(ctx, res, args.finetune)

    console.rule("[bold]現場結果 vs 之前報告的數字", align="left")
    console.print(summary(res.data))
    minutes = (time.perf_counter() - t_start) / 60
    console.print(f"全部完成，{minutes:.1f} 分鐘。結果在 {res.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
