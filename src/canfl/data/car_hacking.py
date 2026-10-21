"""讀 HCRL Car-Hacking 的原始檔，切成一段段連續的錄製。

格式和要注意的地方見 docs/data.md。輸入表示只用訊息數（D06），所以只取時間戳、CAN ID、
是不是注入的訊息，資料欄位不讀。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NORMAL_FILE = "normal_run_data.txt"
ATTACK_FILES = {
    "dos": "DoS_dataset.csv",
    "fuzzy": "Fuzzy_dataset.csv",
    "gear": "gear_dataset.csv",
    "rpm": "RPM_dataset.csv",
}
# 相鄰兩筆隔超過這麼久就當成不同次錄製。同一次錄製裡相鄰兩筆都隔不到 1 秒，
# 錄製之間的空檔最短 22 秒
MAX_GAP_S = 1.0


@dataclass
class Messages:
    ts: np.ndarray  # 秒，float64
    can_id: np.ndarray  # uint16
    injected: np.ndarray  # bool，True 是注入的訊息

    def __len__(self) -> int:
        return len(self.ts)

    def __getitem__(self, s: slice) -> "Messages":
        return Messages(self.ts[s], self.can_id[s], self.injected[s])

    def same_as(self, other: "Messages") -> bool:
        return (
            len(self) == len(other)
            and np.array_equal(self.ts, other.ts)
            and np.array_equal(self.can_id, other.can_id)
            and np.array_equal(self.injected, other.injected)
        )


@dataclass
class Segment:
    name: str  # 例如 dos-0；好幾個檔案共用的片段叫 shared-0
    attack: str  # 有注入訊息的片段是該檔的攻擊種類，沒有的是 normal
    sources: list[str]  # 出現在哪些檔案的第幾段，例如 DoS_dataset.csv#1
    msgs: Messages


def read_attack_csv(path: Path) -> Messages:
    """攻擊檔：時間戳,ID,DLC,DATA[0]..DATA[DLC-1],旗標。欄數隨 DLC 變，換行是 CRLF。"""
    ts, ids, inj = [], [], []
    with open(path, encoding="ascii", newline="") as f:
        for n, line in enumerate(f, 1):
            p = line.rstrip("\r\n").split(",")
            if len(p) != 4 + int(p[2]) or p[-1] not in ("T", "R"):
                raise ValueError(f"{path}:{n} 格式不對：{line!r}")
            ts.append(float(p[0]))
            ids.append(int(p[1], 16))
            inj.append(p[-1] == "T")
    return _check(Messages(np.array(ts), np.array(ids, np.uint16), np.array(inj, bool)), path)


def read_normal_txt(path: Path) -> Messages:
    """正常檔：`Timestamp: <秒> ID: <id> 000 DLC: <n> <資料>`，沒有注入的訊息。"""
    with open(path, encoding="ascii") as f:
        lines = f.read().splitlines()
    # 原始檔最後一行被截斷，只剩時間戳（壓縮檔裡的 .7z 版也一樣）
    if len(lines[-1].split()) < 7:
        lines.pop()
    ts, ids = [], []
    for n, line in enumerate(lines, 1):
        p = line.split()
        ok = len(p) >= 7 and (p[0], p[2], p[5]) == ("Timestamp:", "ID:", "DLC:")
        if not ok or len(p) != 7 + int(p[6]):
            raise ValueError(f"{path}:{n} 格式不對：{line!r}")
        ts.append(float(p[1]))
        ids.append(int(p[3], 16))
    return _check(Messages(np.array(ts), np.array(ids, np.uint16), np.zeros(len(ts), bool)), path)


def _check(msgs: Messages, path: Path) -> Messages:
    if np.any(np.diff(msgs.ts) < 0):
        raise ValueError(f"{path} 的時間戳沒有照順序")
    return msgs


def split_at_gaps(msgs: Messages, max_gap: float = MAX_GAP_S) -> list[Messages]:
    cuts = (np.nonzero(np.diff(msgs.ts) > max_gap)[0] + 1).tolist()
    bounds = [0, *cuts, len(msgs)]
    return [msgs[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def load_segments(raw_dir: Path) -> list[Segment]:
    """讀五個檔案，在空檔處切開，重複的片段只留一份。

    四個攻擊檔的結尾是同一段沒有攻擊的錄製，只留一份，叫 shared-0。
    """
    files = [("normal", NORMAL_FILE, read_normal_txt)]
    files += [(kind, fn, read_attack_csv) for kind, fn in ATTACK_FILES.items()]
    segments: list[Segment] = []
    for kind, fn, read in files:
        for i, part in enumerate(split_at_gaps(read(Path(raw_dir) / fn))):
            source = f"{fn}#{i}"
            dup = next((s for s in segments if s.msgs.same_as(part)), None)
            if dup is not None:
                dup.sources.append(source)
                continue
            attack = kind if part.injected.any() else "normal"
            segments.append(Segment(f"{kind}-{i}", attack, [source], part))
    shared = [s for s in segments if len(s.sources) > 1]
    for n, s in enumerate(shared):
        s.name = f"shared-{n}"
    return segments
