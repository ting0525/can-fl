"""1.1 做好之前的假對方（D33）：直接讀 Car-Hacking 原始檔，連資料欄位一起讀成 `Frames`。

POC 的 `canfl.data.car_hacking` 只讀時間戳和 ID（D06）。資料欄位在這裡另外讀，不去改 1.1 的
程式，模組之間互不影響；1.1 匯出 §1 的報文檔之後，老師改讀報文檔，這支就不用了。

格式見 `docs/data.md`：攻擊檔是 `時間戳,ID,DLC,DATA…,旗標`（R 正常、T 注入）；正常檔是
`Timestamp: <秒> ID: <id> 000 DLC: <n> <資料>`，最後一行被截斷。
"""

from pathlib import Path

import numpy as np

from canfl.teacher.text import Frames

FILES = {
    "normal": "normal_run_data.txt",
    "dos": "DoS_dataset.csv",
    "fuzzy": "Fuzzy_dataset.csv",
    "gear": "gear_dataset.csv",
    "rpm": "RPM_dataset.csv",
}


def _frames(ts, ids, dlcs, rows, inj) -> Frames:
    data = np.zeros((len(rows), 8), np.uint8)
    for k, r in enumerate(rows):
        data[k, : len(r)] = r
    f = Frames(
        np.array(ts, np.float64),
        np.array(ids, np.uint16),
        np.array(dlcs, np.uint8),
        data,
        np.array(inj, bool),
    )
    if np.any(np.diff(f.ts) < 0):
        raise ValueError("時間戳沒有照順序")
    return f


def read_attack_csv(path: Path) -> Frames:
    ts, ids, dlcs, rows, inj = [], [], [], [], []
    with open(path, encoding="ascii", newline="") as f:
        for n, line in enumerate(f, 1):
            p = line.rstrip("\r\n").split(",")
            dlc = int(p[2])
            if len(p) != 4 + dlc or p[-1] not in ("T", "R"):
                raise ValueError(f"{path}:{n} 格式不對：{line!r}")
            ts.append(float(p[0]))
            ids.append(int(p[1], 16))
            dlcs.append(dlc)
            rows.append([int(b, 16) for b in p[3 : 3 + dlc]])
            inj.append(p[-1] == "T")
    return _frames(ts, ids, dlcs, rows, inj)


def read_normal_txt(path: Path) -> Frames:
    ts, ids, dlcs, rows = [], [], [], []
    with open(path, encoding="ascii") as f:
        for n, line in enumerate(f, 1):
            p = line.split()
            if len(p) < 7:  # 最後一行被截斷，只剩時間戳
                continue
            dlc = int(p[6])
            if (p[0], p[2], p[5]) != ("Timestamp:", "ID:", "DLC:") or len(p) != 7 + dlc:
                raise ValueError(f"{path}:{n} 格式不對：{line!r}")
            ts.append(float(p[1]))
            ids.append(int(p[3], 16))
            dlcs.append(dlc)
            rows.append([int(b, 16) for b in p[7:]])
    return _frames(ts, ids, dlcs, rows, [False] * len(ts))


def read(raw_dir: Path, kind: str) -> Frames:
    path = Path(raw_dir) / FILES[kind]
    return read_normal_txt(path) if kind == "normal" else read_attack_csv(path)
