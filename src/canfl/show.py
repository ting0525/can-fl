"""在 terminal 顯示資料集和老師的訓練結果，給 demo 用。

只讀已經有的檔案（原始檔、前處理結果、結果檔），不重算、不用 GPU，實驗在跑時也能用。

用法（主機一 WSL 的 ~/can-fl）：
    uv run python -m canfl.show data       資料集：原始檔、訊息範例、前處理、切分、熱圖
    uv run python -m canfl.show teacher    老師：S7 線性探測、沒看過的攻擊、S7b、訓練過程
加 --step 每一段停下來，按 Enter 再往下；data 加 --attack dos|fuzzy|gear|rpm 換範例和熱圖的攻擊。
"""

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from canfl.data.car_hacking import ATTACK_FILES, NORMAL_FILE
from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import NONIID_CAR, TARGET_BINS, TEACHER_BINS

PROCESSED = DATA / "processed" / "car-hacking-10ms"
RAW = DATA / "raw" / "car-hacking"
# 主機一的結果在 ~/data/can-fl/outputs；沒有時用 repo 的 results/（筆電、CI）
RESULTS = (DATA / "outputs", Path(__file__).resolve().parents[2] / "results")
ATTACKS = CLASSES[1:]
NAME = {"normal": "正常", "dos": "DoS", "fuzzy": "Fuzzy", "gear": "gear", "rpm": "RPM"}
HOW = {
    "dos": "狂送 ID 0000（車上沒有、優先權最高）",
    "fuzzy": "隨機 ID、隨機內容",
    "gear": "假的檔位訊息（ID 043f）",
    "rpm": "假的轉速訊息（ID 0316）",
}
ATTACK_CHANNEL = {"dos": "unknown", "fuzzy": "unknown", "gear": "43f", "rpm": "316"}
FEAT = {
    "F0": "只用訊息數",
    "F1": "MOMENT 通道平均，整個窗口",
    "F2": "MOMENT 通道平均",
    "F3": "F2＋訊息數",
    "F4": "MOMENT 每個通道分開",
    "F5": "F4＋訊息數",
}
NORMAL_START = 1000  # 正常行駛第 10.00 秒起，跟原理圖解 Q11 同一段


def load_results(name: str) -> dict:
    for d in RESULTS:
        if (d / name).exists():
            return json.loads((d / name).read_text(encoding="utf-8"))
    raise SystemExit(f"找不到 {name}（找過 {', '.join(str(d) for d in RESULTS)}）")


def pct(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def num(v, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def minutes(s: float) -> str:
    return f"{s / 60:.1f} 分"


def det(v) -> Text:
    """抓到幾成：九成以上綠、五成以下紅。"""
    if v is None:
        return Text("—", style="dim")
    return Text(pct(v), style="bold green" if v >= 0.9 else "red" if v < 0.5 else "yellow")


def fpr(v) -> Text:
    """誤報率：5% 以上紅、2% 以上黃；不到 1% 多留一位小數。"""
    if v is None:
        return Text("—", style="dim")
    text = f"{100 * v:.2f}%" if v < 0.01 else pct(v)
    return Text(text, style="red" if v >= 0.05 else "yellow" if v >= 0.02 else "")


def table(head: list[str], left: int = 1, **kw) -> Table:
    """前 left 欄靠左，其他靠右。"""
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", title_justify="left", **kw)
    for i, h in enumerate(head):
        t.add_column(h, justify="left" if i < left else "right")
    return t


def note(*lines: str) -> Text:
    return Text("\n".join(f"• {x}" for x in lines), style="dim")


# ---------------------------------------------------------------- 資料集


def heat_color(v: float) -> str:
    """跟原理圖解的熱圖一樣：深淺是 min(1, √(則數 / 8))。"""
    a = min(1.0, (float(v) / 8) ** 0.5)
    lo, hi = (38, 38, 44), (255, 96, 64)
    return "#" + "".join(f"{round(x + (y - x) * a):02x}" for x, y in zip(lo, hi, strict=True))


def heat_block(x: np.ndarray, inj: np.ndarray) -> Text:
    """x 是 [格, 通道] 的訊息數。一個字元畫兩格（左半、右半），最後一列標出有注入的格。"""
    t = Text()
    for c in range(x.shape[1]):
        for i in range(0, len(x), 2):
            t.append("▌", style=f"{heat_color(x[i, c])} on {heat_color(x[i + 1, c])}")
        t.append("\n")
    for i in range(0, len(x), 2):
        left, right = ("#ff3b30" if inj[j] else "#26262c" for j in (i, i + 1))
        t.append("▌", style=f"{left} on {right}")
    return t


def first_injection(path: Path, before: int = 6, after: int = 9) -> tuple[list[list[str]], int]:
    """從攻擊檔開頭讀到第一則注入的訊息，回傳它前後幾行（拆成欄位）和第一則注入在第幾列。"""
    prev, rows = deque(maxlen=before), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\r\n").split(",")
            if rows or p[-1] == "T":
                rows.append(p)
                if len(rows) == after:
                    break
            else:
                prev.append(p)
    return list(prev) + rows, len(prev)


def files_view(seg: dict) -> list:
    shared = seg["shared-0"]
    t = table(["檔案", "大小", "訊息（則）", "其中注入", "長度", "內容"])
    t.columns[-1].justify = "left"

    def size(name: str) -> str:
        p = RAW / name
        return f"{p.stat().st_size / 1e6:,.0f} MB" if p.exists() else "—"

    n = seg["normal-0"]
    t.add_row(
        NORMAL_FILE,
        size(NORMAL_FILE),
        f"{n['messages']:,}",
        "0",
        minutes(n["duration_s"]),
        "正常行駛，沒有攻擊",
    )
    for a in ATTACKS:
        s = seg[f"{a}-0"]
        t.add_row(
            ATTACK_FILES[a],
            size(ATTACK_FILES[a]),
            f"{s['messages'] + shared['messages']:,}",
            Text(f"{s['injected']:,}", style="red"),
            f"{s['duration_s'] / 60:.1f}＋{minutes(shared['duration_s'])}",
            HOW[a],
        )
    return [
        t,
        note(
            "原始檔的一行就是一則 CAN 訊息。攻擊檔裡每次注入 3–5 秒、停 3 秒，重複約 300 次。",
            f"四個攻擊檔最後的 {minutes(shared['duration_s'])}（{shared['messages']:,} 則）"
            "是同一段正常資料，只用一次（docs/data.md）。",
            "韓國高麗大學 HCRL 在實車上經 OBD-II 錄的；學術用途，原始檔不轉發。",
        ),
    ]


def sample_view(attack: str) -> list:
    path = RAW / ATTACK_FILES[attack]
    if not path.exists():
        return [Text(f"（找不到原始檔 {path}）", style="red")]
    rows, k = first_injection(path)
    t = table(["時間戳（秒）", "ID", "DLC", "DATA（內容）", "R／T"], left=5)
    for p in rows:
        style = "bold red" if p[-1] == "T" else ""
        t.add_row(
            p[0], p[1], p[2], " ".join(p[3:-1]), "T 注入" if p[-1] == "T" else "R 正常", style=style
        )
    return [
        Text("原始檔裡的一行：", style="dim") + Text(",".join(rows[k]), style="red"),
        t,
        note(
            "時間戳：收到的時間；ID：訊息的種類（同一種訊息一直用同一個 ID）；"
            "DLC：DATA 有幾個位元組；R 是正常、T 是攻擊者注入的。",
            "前處理只用時間戳和 ID，數每 10 毫秒每個 ID 來了幾則；DATA 不用。",
        ),
    ]


def preprocess_view(meta: dict) -> list:
    ch, bin_s = meta["channels"], meta["bin_s"]
    intro = Text(
        f"每 {bin_s * 1000:.0f} 毫秒切一格，數每個 ID 在這一格來了幾則。每個 ID 一個通道："
        f"正常行駛會出現的 {len(ch) - 2} 個 ID，加上「未知 ID」（DoS、Fuzzy 用的）和「總數」，"
        f"一格有 {len(ch)} 個數字。"
    )
    segs = table(["片段", "種類", "長度", "訊息（則）", "其中注入", "格數"], left=2)
    for s in meta["segments"]:
        segs.add_row(
            s["name"],
            NAME[s["attack"]],
            minutes(s["duration_s"]),
            f"{s['messages']:,}",
            f"{s['injected']:,}",
            f"{s['bins']:,}",
        )
    total = {
        k: sum(s[k] for s in meta["segments"])
        for k in ("duration_s", "messages", "injected", "bins")
    }
    segs.add_row(
        "合計",
        "",
        minutes(total["duration_s"]),
        f"{total['messages']:,}",
        f"{total['injected']:,}",
        f"{total['bins']:,}",
        style="bold",
    )
    ws = meta["window_stats"]
    win = table(["窗口", "長度", *(NAME[c] for c in CLASSES)], left=2)
    for name, n, key in (
        ("老師", TEACHER_BINS, "teacher-512-last64"),
        ("學生", TARGET_BINS, "student-64"),
    ):
        win.add_row(name, f"{n} 格（{n * bin_s:.2f} 秒）", *(f"{ws[key][c]:,}" for c in CLASSES))
    return [
        intro,
        Text("通道：" + " ".join(ch), style="cyan"),
        segs,
        Text("切成窗口（這裡數的是不重疊的窗口）：", style="bold"),
        win,
        note(
            "窗口最後 64 格裡有注入的訊息就算攻擊；老師和學生判斷的是同一段時間（D17）。",
            "片段：遇到超過 1 秒的空檔就切開；shared-0 是四個攻擊檔共用的結尾。",
        ),
    ]


def split_view(summary: dict) -> list:
    intro = Text(
        "每個片段切成 60 秒一塊，照 20／60／20 隨機分給公開、本地、測試（D18）。"
        "照時間切、不隨機抽窗口：相鄰窗口有重疊，隨機抽會讓測試資料洩漏到訓練。"
    )
    parts = table(["用途", "秒數", *(NAME[c] for c in CLASSES), "給誰用"])
    parts.columns[-1].justify = "left"
    for key, name, who in (
        ("public", "公開", "老師訓練、做知識包；FL 時每台車都拿得到"),
        ("test", "測試", "所有方法共用的測試集"),
    ):
        s = summary[key]
        parts.add_row(name, f"{s['seconds']:,.0f}", *(f"{s['windows'][c]:,}" for c in CLASSES), who)
    car_attack = {car: a for a, car in NONIID_CAR.items()}
    cars = table(
        ["車", "IID 秒數", "IID 正常／攻擊", "Non-IID 遇到", "Non-IID 秒數", "Non-IID 正常／攻擊"]
    )

    def windows(w: dict) -> str:
        return f"{w['normal']:,}／{sum(w[a] for a in ATTACKS):,}"

    for car, (i, n) in enumerate(
        zip(summary["local"]["iid"]["1.0"], summary["local"]["noniid"]["1.0"], strict=True)
    ):
        a = car_attack[car]
        cars.add_row(
            f"車 {car}",
            f"{i['seconds']:,.0f}",
            windows(i["windows"]),
            "只有正常" if a == "normal" else NAME[a],
            f"{n['seconds']:,.0f}",
            windows(n["windows"]),
        )
    return [
        intro,
        Text("公開、測試（老師的窗口：512 格，每 64 格一個）：", style="bold"),
        parts,
        Text("本地資料分給 5 台車（學生的窗口：64 格、不重疊）：", style="bold"),
        cars,
        note(
            "IID：本地的塊照時間順序輪流發給 5 台車，每台車都看過所有攻擊。",
            "Non-IID：每台車只遇過一種攻擊，第 5 台只有正常資料。",
            "本地資料另取 10%、1%：Car-Hacking 很容易，資料少時才看得出老師有沒有幫上忙。",
        ),
    ]


def heat_view(meta: dict, counts: np.ndarray, injected: np.ndarray, attack: str) -> list:
    ch, bin_s = meta["channels"], meta["bin_s"]
    seg = {s["name"]: s for s in meta["segments"]}
    s = seg[f"{attack}-0"]
    off = s["bin_offset"]
    first = int(np.argmax(injected[off : off + s["bins"]] > 0))
    a0 = off + max(0, first - 16)  # 第一次注入前 0.16 秒起
    n0 = seg["normal-0"]["bin_offset"] + NORMAL_START
    n = TARGET_BINS
    grid = Table.grid(padding=(0, 2))
    labels = Text("\n".join(f"{c:>7}" for c in ch) + "\n   注入", style="cyan")
    grid.add_row(
        "",
        Text(f"正常（第 {NORMAL_START * bin_s:.2f} 秒起）", style="bold"),
        Text(f"{NAME[attack]}（{s['name']} 第 {(a0 - off) * bin_s:.2f} 秒起）", style="bold"),
    )
    grid.add_row(
        labels,
        heat_block(counts[n0 : n0 + n], injected[n0 : n0 + n]),
        heat_block(counts[a0 : a0 + n], injected[a0 : a0 + n]),
    )
    axis = Text(f"0{' ' * 13}0.32{' ' * 10}0.64 秒", style="dim")
    grid.add_row("", axis, axis)
    legend = Text("顏色：每格來了幾則  ")
    for v in (0, 1, 2, 4, 8):
        legend.append("  ", style=f"on {heat_color(v)}").append(f" {v}{'+' if v == 8 else ''}  ")
    c = ch.index(ATTACK_CHANNEL[attack])
    row = Text(f"{ch[c]} 這一列每格的則數（一列 32 格 = 0.32 秒）：", style="bold")
    for name, start, style in (("正常", n0, ""), (NAME[attack], a0, "red")):
        for half in (0, n // 2):
            x = counts[start + half : start + half + n // 2, c]
            label = name if half == 0 else ""
            row.append(f"\n{label:>6} " + "".join(f"{v:>3}" for v in x), style=style)
    return [
        grid,
        legend,
        row,
        note(
            "一個字元左右兩半各是一格（10 毫秒），一列是一個通道，共 64 格 = 學生的一個窗口。",
            "最下面一列紅色的格子有注入的訊息。",
        ),
    ]


def data_sections(attack: str) -> list:
    meta, counts, injected = load_processed(PROCESSED)
    split = json.loads((PROCESSED / "split-seed0.json").read_text(encoding="utf-8"))
    seg = {s["name"]: s for s in meta["segments"]}
    return [
        ("1. 原始檔：HCRL Car-Hacking", files_view(seg)),
        (f"2. 原始訊息：{ATTACK_FILES[attack]} 第一次注入前後", sample_view(attack)),
        ("3. 前處理：每 10 毫秒數一次", preprocess_view(meta)),
        ("4. 切分：公開、本地（5 台車）、測試", split_view(split["summary"])),
        (
            f"5. 熱圖：正常 vs {NAME[attack]} 攻擊（各 0.64 秒）",
            heat_view(meta, counts, injected, attack),
        ),
    ]


# ---------------------------------------------------------------- 老師


def intro_view(s07: dict, bench: dict) -> list:
    b16 = next(r for r in bench["runs"] if r["precision"] == "bf16" and r["batch"] == 16)
    cs = s07["config"]["Cs"]
    n_test = int(np.sum(s07["main"]["B-F0"]["five"]["confusion"]))
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", no_wrap=True)
    for k, v in (
        ("模型", f"{bench['model']}（{bench['params_m']:.0f} 百萬參數），本體不動"),
        (
            "輸入",
            f"{TEACHER_BINS} 格（5.12 秒）× 29 個通道；每個通道各自正規化，每 8 格切一個 patch",
        ),
        ("輸出", "每個窗口 29 × 64 × 1024 個數字（通道 × patch × 特徵），再整理成 F0–F5 六種特徵"),
        (
            "速度",
            f"{bench['gpu']}，bf16、批次 16：每秒 {b16['windows_per_s']} 個窗口，"
            f"顯存 {b16['peak_reserved_gib']:.1f} GiB",
        ),
        (
            "線性探測",
            f"特徵標準化 → 邏輯斯迴歸（L2）；C 從 {cs[0]:g}–{cs[-1]:g} 共 {len(cs)} 個值裡，"
            f"用公開資料的 {s07['config']['folds']} 折分組交叉驗證挑",
        ),
        ("評估", f"測試集 {n_test:,} 個窗口（沒參與訓練）"),
        ("任務", "A 二分類（正常／攻擊）；B 五類；X1 訓練時拿掉一種攻擊，看測試時抓不抓得到"),
    ):
        grid.add_row(k, v)
    return [grid]


def probe_view(s07: dict) -> list:
    m = s07["main"]
    t = table(["特徵", "說明", "維度", "二分類 F1", "誤報率", "AUROC", "五類 macro F1"], left=2)
    best_a = max(FEAT, key=lambda f: m[f"A-{f}"]["binary"]["f1"])
    best_b = max(FEAT, key=lambda f: m[f"B-{f}"]["five"]["macro_f1"])
    for f, desc in FEAT.items():
        a, b = m[f"A-{f}"], m[f"B-{f}"]
        t.add_row(
            f,
            desc,
            f"{a['dim']:,}",
            Text(num(a["binary"]["f1"], 4), style="bold green" if f == best_a else ""),
            fpr(a["binary"]["false_positive_rate"]),
            num(a["binary"]["auroc"], 4),
            Text(num(b["five"]["macro_f1"]), style="bold green" if f == best_b else ""),
        )
    f1s = [m[f"A-{f}"]["binary"]["f1"] for f in FEAT]
    return [
        t,
        note(
            f"二分類全部飽和（F1 {min(f1s):.3f}–{max(f1s):.3f}），看不出差別。",
            f"五類 {best_b}（{FEAT[best_b]}）最好 {m[f'B-{best_b}']['five']['macro_f1']:.3f}："
            "Car-Hacking 的攻擊都改變訊息數，MOMENT 每個窗口各自正規化，反而分不清 DoS 和 Fuzzy。",
        ),
    ]


def x1_view(s07: dict) -> list:
    x1 = s07["x1"]
    t = table(["特徵", "說明", *(f"沒看過 {NAME[a]}" for a in ATTACKS), "誤報率（平均）"], left=2)
    for f, desc in FEAT.items():
        rs = [x1[f"{f}-{a}"] for a in ATTACKS]
        mean_fpr = sum(r["false_positive_rate"] for r in rs) / len(rs)
        t.add_row(f, desc, *(det(r["held_out_detection"]) for r in rs), fpr(mean_fpr))

    def got(f: str, a: str) -> str:
        return pct(x1[f"{f}-{a}"]["held_out_detection"])

    return [
        t,
        note(
            f"只用訊息數（F0）：沒看過 gear 只抓到 {got('F0', 'gear')}、RPM {got('F0', 'rpm')}。",
            f"MOMENT 通道平均（F2）：{got('F2', 'gear')}、{got('F2', 'rpm')}。"
            "→ 老師的價值在推廣到沒看過的攻擊（Non-IID 時每台車只看過一種攻擊）。",
        ),
    ]


def s07b_rows(s07: dict, r: dict) -> list[tuple]:
    """S7b 的代表做法。每列：(名稱, 二分類 F1, 誤報率, 五類 macro F1, 沒看過 gear, 沒看過 RPM,
    無標籤)。監督式的「沒看過」是 X1；異常偵測只用正常資料，每種攻擊都沒看過。"""

    def sup(name, a, b, x1):
        return (
            name,
            a["binary"]["f1"],
            a["binary"]["false_positive_rate"],
            b["five"]["macro_f1"],
            x1["gear"]["held_out_detection"],
            x1["rpm"]["held_out_detection"],
            False,
        )

    def ano(name, x):
        d = x["detection_by_attack"]
        return name, x["f1"], x["false_positive_rate"], None, d["gear"], d["rpm"], True

    def s7(f):
        x1 = {a: s07["x1"][f"{f}-{a}"] for a in ("gear", "rpm")}
        return sup(f"S7 {f} {FEAT[f]}（線性）", s07["main"][f"A-{f}"], s07["main"][f"B-{f}"], x1)

    def staged(name, stage, a, b, x1):
        g = r[stage]
        return sup(name, g[a], g[b], {h: g[x1.format(h)] for h in ("gear", "rpm")})

    t4 = max(r["t4"].values(), key=lambda x: x["f1"])
    return [
        s7("F0"),
        s7("F2"),
        staged("T1 MLP 分類頭（F2）", "t1", "F2-A", "F2-B", "F2-x1-{}"),
        staged("T2 每個通道共用分類頭", "t2", "F4-A", "F4-B", "F4-x1-{}"),
        ano("T3 訊息數＋高斯異常偵測", r["t3"]["F0-gauss"]),
        ano("T3 MOMENT F2＋高斯異常偵測", r["t3"]["F2-gauss"]),
        ano("T4 零樣本重建（最好的一種）", t4),
        staged("T5 自監督適應後（F2）", "t5", "A-F2", "B-F2", "x1-F2-{}"),
        staged("T6 LoRA 微調", "t6", "A", "B", "x1-{}"),
        staged("T7 全參數微調", "t7", "A", "B", "x1-{}"),
        staged("T8 MOMENT-small（F2）", "t8", "small-A-F2", "small-B-F2", "small-x1-F2-{}"),
        staged("T8 MOMENT-base（F2）", "t8", "base-A-F2", "base-B-F2", "base-x1-F2-{}"),
        staged(
            "T9 Chronos-Bolt-base（F2）",
            "t9",
            "chronos-bolt-base-A-F2",
            "chronos-bolt-base-B-F2",
            "chronos-bolt-base-x1-F2-{}",
        ),
        staged(
            "T9 Chronos-2（F2）", "t9", "chronos-2-A-F2", "chronos-2-B-F2", "chronos-2-x1-F2-{}"
        ),
    ]


def s07b_view(s07: dict, r: dict) -> list:
    t = table(["做法", "二分類 F1", "誤報率", "五類 macro F1", "沒看過 gear", "沒看過 RPM"])
    for name, f1, fp, mf1, gear, rpm, unlabeled in s07b_rows(s07, r):
        label = Text(name, style="bold" if name.startswith("T2") else "")
        if unlabeled:
            label.append("（無標籤）", style="dim")
        t.add_row(label, num(f1, 4), fpr(fp), num(mf1), det(gear), det(rpm))
    t0 = table(["特徵", *(f"沒看過 {NAME[a]}" for a in ATTACKS), "誤報率（平均）"])
    for f in FEAT:
        rs = [r["t0"][f"{f}-{a}"] for a in ATTACKS]
        mean_fpr = sum(x["false_positive_rate"] for x in rs) / len(rs)
        t0.add_row(f"{f} {FEAT[f]}", *(det(x["held_out_detection"]) for x in rs), fpr(mean_fpr))
    return [
        Text(
            "在測試集上比（沒看過的攻擊：監督式是 X1；異常偵測只用正常資料，本來就沒看過攻擊）：",
            style="bold",
        ),
        t,
        note(
            "T2 每個通道共用分類頭：本體不動，推廣最好；代價是分不出種類。",
            "LoRA、全參數微調：已知攻擊沒有變好，誤報率變高。",
            "零樣本重建抓不到偽造 ID（gear、RPM）；MOMENT 大小、換成 Chronos 都差不多。",
            "只用訊息數的高斯異常偵測（沒有攻擊標籤）也全抓到 → Car-Hacking 太容易，建議加 ROAD。",
        ),
        Text(
            "\nT0：只用公開資料做「拿掉一種攻擊」的交叉驗證，用來挑老師的特徵（不看測試集）：",
            style="bold",
        ),
        t0,
    ]


def training_view(s07: dict, r: dict) -> list:
    cs = s07["config"]["Cs"]
    m = s07["main"]
    cv = table(["特徵", *(f"C={c:g}" for c in cs), "訓練秒數"])
    for f in FEAT:
        a = m[f"A-{f}"]
        cells = [
            Text(num(a["cv"][str(float(c))]), style="bold reverse" if c == a["C"] else "")
            for c in cs
        ]
        cv.add_row(f, *cells, f"{a['fit_s']:.0f}")
    ft = table(
        [
            "做法",
            "任務",
            "訓練窗口",
            "第 1 輪",
            "第 2 輪",
            "第 3 輪",
            "挑第幾輪",
            "顯存峰值",
            "時間",
        ],
        left=2,
    )
    task = {"A": "二分類", "B": "五類"} | {f"x1-{a}": f"拿掉 {NAME[a]}" for a in ATTACKS}
    for stage, name in (("t6", "LoRA"), ("t7", "全參數")):
        for key, x in r[stage].items():
            ch = x["chosen"]
            cells = [
                Text(
                    f"{h['loss']:.3f}／{h['val']:.3f}",
                    style="bold reverse" if h["epoch"] == ch["epoch"] else "",
                )
                for h in x["cv"]["history"]
            ]
            ft.add_row(
                name,
                task[key],
                f"{ch['train_windows']:,}",
                *cells,
                str(ch["epoch"]),
                f"{x['cv']['peak_gib']:.1f} GiB",
                f"{x['fit_s'] / 60:.0f} 分",
            )
    ssl = r["t5"]["ssl"]["history"]
    vals = " → ".join(f"{h['val']:.3f}" for h in ssl)
    return [
        Text(
            "線性探測：每種特徵試 6 個 C，公開資料上的交叉驗證 F1（任務 A；反白是挑中的）：",
            style="bold",
        ),
        cv,
        Text(
            "\n微調 MOMENT（T6 LoRA、T7 全參數）：每一輪的 loss／驗證分數（反白是挑中的那一輪）：",
            style="bold",
        ),
        ft,
        note(
            "線性探測只訓練最後的邏輯斯迴歸，一組幾十秒；微調要動 MOMENT 本體，一組 20–25 分鐘。",
            f"T5 自監督適應（遮住 30% 的 patch 再補回，{len(ssl) - 1} 輪）：驗證重建誤差 {vals}。",
        ),
    ]


def teacher_sections() -> list:
    s07, s07b = load_results("s07-results.json"), load_results("s07b-results.json")
    bench = load_results("s06-bench.json")
    return [
        ("1. 老師：MOMENT 線性探測", intro_view(s07, bench)),
        ("2. S7：六種特徵", probe_view(s07)),
        ("3. 沒看過的攻擊（X1）：訓練時拿掉一種攻擊", x1_view(s07)),
        ("4. S7b：老師的其他做法 T0–T9", s07b_view(s07, s07b)),
        ("5. 訓練過程", training_view(s07, s07b)),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="在 terminal 顯示資料集和老師的訓練結果")
    ap.add_argument("what", choices=["data", "teacher"])
    ap.add_argument("--attack", choices=ATTACKS, default="gear", help="data：範例和熱圖用哪種攻擊")
    ap.add_argument("--step", action="store_true", help="每一段停下來，按 Enter 再往下")
    args = ap.parse_args(argv)
    # 經 SSH 進 WSL 時沒有 COLORTERM，rich 會降成 256 色；Windows Terminal 支援全彩，熱圖才分得清楚
    color = "truecolor" if sys.stdout.isatty() else None
    console = Console(highlight=False, color_system=color)
    sections = data_sections(args.attack) if args.what == "data" else teacher_sections()
    for i, (title, parts) in enumerate(sections):
        if args.step and i > 0:
            console.input("[dim]按 Enter 看下一段…[/]")
        console.rule(f"[bold]{title}", align="left")
        for p in parts:
            console.print(p)
        console.print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
