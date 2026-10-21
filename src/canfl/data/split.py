"""資料切分（S5）：每個片段切成 60 秒一塊，隨機分給公開、本地、測試，本地再分給 5 台車。

做法和理由見決策 D18，窗口的標註方式見 D17。

用法：uv run python -m canfl.data.split [--processed 目錄] [--seed 0]
輸出 <processed>/split-seed<seed>.json：每一塊的位置、分到哪裡，以及切分統計。
"""

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from canfl.data.bins import windows
from canfl.data.preprocess import CLASSES, DATA, load_processed

BLOCK_S = 60
RATIOS = {"public": 0.2, "local": 0.6, "test": 0.2}
N_CARS = 5
# Non-IID：每台車只遇過一種攻擊，第 5 台車沒遇過攻擊；正常的片段也給第 5 台
NONIID_CAR = {"dos": 0, "fuzzy": 1, "gear": 2, "rpm": 3, "normal": 4}
SETTINGS = ("iid", "noniid")
FRACTIONS = (1.0, 0.1, 0.01)
TEACHER_BINS = 512
TARGET_BINS = 64  # 標註看窗口最後幾格，也是學生窗口的長度（D17）


@dataclass(frozen=True)
class Block:
    segment: int  # meta["segments"] 的索引
    start: int  # 在 bins.npz 裡的格位置
    end: int
    part: str  # public、local、test
    car_iid: int | None = None  # 分到本地時，IID 設定下給哪台車
    car_noniid: int | None = None


def make_split(meta: dict, seed: int = 0, block_s: float = BLOCK_S) -> list[Block]:
    """每個片段各自切塊、各自照比例隨機分配，所以每種攻擊在三份裡的比例都一樣。"""
    rng = np.random.default_rng(seed)
    block_bins = round(block_s / meta["bin_s"])
    blocks = []
    dealt = 0  # IID：本地的塊照時間順序輪流發給各車，跨片段接著發
    for i, s in enumerate(meta["segments"]):
        n = math.ceil(s["bins"] / block_bins)
        n_public = round(n * RATIOS["public"])
        n_test = round(n * RATIOS["test"])
        parts = np.array(
            ["public"] * n_public + ["test"] * n_test + ["local"] * (n - n_public - n_test)
        )
        parts = parts[rng.permutation(n)]
        for b, part in enumerate(parts.tolist()):
            start = s["bin_offset"] + b * block_bins
            end = s["bin_offset"] + min((b + 1) * block_bins, s["bins"])
            cars = {}
            if part == "local":
                cars = {"car_iid": dealt % N_CARS, "car_noniid": NONIID_CAR[s["attack"]]}
                dealt += 1
            blocks.append(Block(i, start, end, part, **cars))
    return blocks


def select(
    blocks: list[Block],
    part: str,
    setting: str | None = None,
    car: int | None = None,
    fraction: float = 1.0,
) -> list[tuple[int, int, int]]:
    """挑出符合條件的塊，時間上相連的合併，回傳 [(片段, 起, 迄)]。

    fraction < 1 時，每個片段只取最前面那部分（連續的一段），所以 1% ⊂ 10% ⊂ 100%。
    """
    chosen = [
        b for b in blocks if b.part == part and (car is None or getattr(b, f"car_{setting}") == car)
    ]
    ranges: list[tuple[int, int, int]] = []
    for b in chosen:
        if ranges and ranges[-1][0] == b.segment and ranges[-1][2] == b.start:
            ranges[-1] = (b.segment, ranges[-1][1], b.end)
        else:
            ranges.append((b.segment, b.start, b.end))
    return ranges if fraction >= 1 else _take_fraction(ranges, fraction)


def _take_fraction(
    ranges: list[tuple[int, int, int]], fraction: float
) -> list[tuple[int, int, int]]:
    out = []
    for seg in dict.fromkeys(r[0] for r in ranges):
        rs = [r for r in ranges if r[0] == seg]
        keep = math.ceil(sum(e - s for _, s, e in rs) * fraction)
        for _, s, e in rs:
            if keep <= 0:
                break
            out.append((seg, s, min(e, s + keep)))
            keep -= e - s
    return out


def make_windows(
    ranges: list[tuple[int, int, int]],
    injected: np.ndarray,
    attacks: list[str],
    length: int,
    stride: int = TARGET_BINS,
    label_bins: int = TARGET_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """在每個範圍裡切窗口，不跨範圍。回傳 (起點, 類別)。

    窗口是 counts[起點 : 起點 + length]；類別是 CLASSES 的索引，看窗口最後 label_bins 格。
    """
    starts, labels = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for seg, a, b in ranges:
        st, n_inj = windows(injected[a:b], length, stride, label_bins)
        starts.append(st + a)
        labels.append(np.where(n_inj > 0, CLASSES.index(attacks[seg]), 0))
    return np.concatenate(starts), np.concatenate(labels)


def summarize(blocks: list[Block], meta: dict, injected: np.ndarray) -> dict:
    """各份資料的秒數和窗口數。公開和測試集列老師的窗口，本地列學生的窗口。"""
    attacks = [s["attack"] for s in meta["segments"]]

    def stats(ranges, length):
        _, labels = make_windows(ranges, injected, attacks, length)
        return {
            "seconds": round(sum(e - s for _, s, e in ranges) * meta["bin_s"], 1),
            "windows": {c: int((labels == k).sum()) for k, c in enumerate(CLASSES)},
        }

    # 學生在測試集上也用這些窗口的最後 64 格評估，跟老師比的是同一批時間點
    out = {part: stats(select(blocks, part), TEACHER_BINS) for part in ("public", "test")}
    out["local"] = {
        setting: {
            str(f): [
                stats(select(blocks, "local", setting, car, f), TARGET_BINS)
                for car in range(N_CARS)
            ]
            for f in FRACTIONS
        }
        for setting in SETTINGS
    }
    return out


def load_split(path: Path) -> list[Block]:
    return [Block(**b) for b in json.loads(Path(path).read_text(encoding="utf-8"))["blocks"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    meta, _, injected = load_processed(args.processed)
    blocks = make_split(meta, args.seed)
    summary = summarize(blocks, meta, injected)
    out = {
        "seed": args.seed,
        "block_s": BLOCK_S,
        "ratios": RATIOS,
        "noniid_car": NONIID_CAR,
        "source_git_commit": meta["git_commit"],
        "summary": summary,
        "blocks": [asdict(b) for b in blocks],
    }
    path = args.processed / f"split-seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    _print_report(summary)
    print(f"\n輸出在 {path}")
    return 0


def _print_report(summary: dict) -> None:
    def row(name, st):
        w = st["windows"]
        return f"| {name} | {st['seconds']} | " + " | ".join(str(w[c]) for c in CLASSES) + " |"

    head = "| 秒數 | " + " | ".join(CLASSES) + " |"
    print(f"公開、測試（老師的窗口，512 格、每 64 格一個）：\n| 份 {head}\n|---" + "|---" * 6 + "|")
    print(row("public", summary["public"]))
    print(row("test", summary["test"]))
    for setting in SETTINGS:
        print(
            f"\n本地 {setting}（學生的窗口，64 格）：\n| 比例 | 車 {head}\n|---|---"
            + "|---" * 6
            + "|"
        )
        for f, cars in summary["local"][setting].items():
            for car, st in enumerate(cars):
                print(f"| {float(f):.0%} " + row(f"car{car}", st))


if __name__ == "__main__":
    sys.exit(main())
