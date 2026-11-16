"""2.2-9 老師用的 ROAD 資料：讀 candump 紀錄、用中繼資料標出注入報文、配對切分。

1.2 做好之前的替身（D33）。ROAD（Verma 等 PLOS ONE 2024；Zenodo 10462796，CC BY 4.0）：
- 紀錄是 candump 格式 `(時間戳) can0 ID#資料`，資料補滿 8 個位元組，DLC 一律當 8。
- 每筆報文沒有標籤。照 `capture_metadata.json` 的 `injected_aid`、`injection_data`
  （X 是沒改的半位元組）、`injection_interval`（從錄製開始算的秒數）標：
  區間內、ID 相同、資料符合的報文是注入的。
- Fuzzing 的 ID 是 XXX（任何 ID）：區間內、資料全是 FF 的報文才是注入的（Verma 2024 p.21）；
  Accelerator 的 ID、資料、區間都是 null：錄製前就動了手腳，整段都當攻擊（沒有注入報文，另外報）。
- `_masquerade` 是同一段錄製把衝突的正常報文拿掉的版本（D31：跟注入版配對切）。
  偽裝版在區間外的報文跟注入版一樣，所以它的正常窗口不用（避免重複）。

切分有兩版，`make_blocks(..., scheme=)` 選：

- v1（D37 的替身，2.2-9～2.2-12 的 22 組老師都用這版）：每段 60 秒一塊、15／5／60／20。
  攻擊錄製很多只有幾十秒，每段各自四捨五入會整段分到本地，所以同一種攻擊「有注入報文的塊」
  合在一起分配，塊數夠的話測試、公開、驗證各至少一塊；沒有注入的塊照比例分；
  注入版和偽裝版的第 k 塊放同一邊。
- v2（D42，11/15 使用者決定）：正常錄製每段 15 秒一塊、各段照 15／5／60／20 抽籤；
  攻擊錄製整檔分（Blevins 2021、Moriano 2022／2026 都是攻擊錄製整檔拿去評估）：
  每種攻擊的檔用種子打亂，第 1 個給測試、第 2 個給公開、第 3 個給驗證、其餘給測試
  （3 個檔＝公開 1、驗證 1、測試 1；Accelerator 4 個檔多 1 個測試；冷卻液只有 1 個檔，只進測試）。
  偽裝版跟同一個注入檔放同一組。本地組只有正常錄製（D31：車上只放正常流量）。
"""

import json
from pathlib import Path

import numpy as np

from canfl.teacher.dataset import BLOCK_S, MAX_GAP_S, RATIOS, Segment
from canfl.teacher.text import Frames, same_id_gaps_ms

SPLITS = ("v1", "v2")
BLOCK_S_V2 = 15.0  # D42：正常錄製的塊長（v1 是 BLOCK_S＝60 秒）

CATEGORIES = [
    "correlated_signal",
    "max_engine_coolant_temp",
    "max_speedometer",
    "reverse_light_off",
    "reverse_light_on",
    "fuzzing",
    "accelerator",
]
LABELS = {"normal": 0}
for _i, _c in enumerate(CATEGORIES, 1):
    LABELS[_c] = _i
for _i, _c in enumerate(CATEGORIES[:5], len(CATEGORIES) + 1):
    LABELS[f"masq_{_c}"] = _i
ATTACKS = {v: k for k, v in LABELS.items() if v}


def read_log(path: Path) -> Frames:
    ts, ids, rows = [], [], []
    with open(path, encoding="ascii") as f:
        for n, line in enumerate(f, 1):
            p = line.split()
            if len(p) < 3:
                continue
            if not (p[0].startswith("(") and p[0].endswith(")")) or "#" not in p[2]:
                raise ValueError(f"{path}:{n} 格式不對：{line!r}")
            i, d = p[2].split("#", 1)
            ts.append(float(p[0][1:-1]))
            ids.append(int(i, 16))
            rows.append(d)
    data = np.zeros((len(rows), 8), np.uint8)
    for k, d in enumerate(rows):
        b = bytes.fromhex(d)[:8]
        data[k, : len(b)] = list(b)
    f = Frames(
        np.array(ts, np.float64),
        np.array(ids, np.uint16),
        np.full(len(ts), 8, np.uint8),
        data,
        np.zeros(len(ts), bool),
    )
    order = np.argsort(f.ts, kind="stable")
    if np.any(np.diff(f.ts) < 0):  # 保險：時間戳倒退就照時間排好（ROAD 的 45 個檔都沒有）
        f = Frames(f.ts[order], f.can_id[order], f.dlc[order], f.data[order], f.injected[order])
    return f


def category(name: str) -> tuple[str, bool]:
    """capture 名稱 → (攻擊種類, 是不是偽裝版)。"""
    masq = name.endswith("_masquerade")
    base = name[: -len("_masquerade")] if masq else name
    cat = base.split("_attack")[0]
    if cat not in CATEGORIES:
        raise ValueError(f"不認得的攻擊：{name}")
    return cat, masq


def injected_mask(f: Frames, meta: dict, cat: str) -> np.ndarray:
    """區間內、ID 相同（Fuzzing 的 ID 是 XXX，任何 ID）、資料符合（X 是沒改的）的報文是注入的。

    欄位名稱照實際的 capture_metadata.json：injection_id、injection_data_str、injection_interval
    （readme 寫的 injected_aid、injection_data 也接受）。Accelerator 沒有區間：整段當攻擊狀態。
    """
    interval = meta.get("injection_interval")
    if cat == "accelerator" or not interval:
        return np.ones(len(f), bool)
    t = np.round(f.ts - f.ts[0], 6)  # 四捨五入到微秒：邊界上的報文才不會因為浮點誤差漏掉
    a, b = interval
    ok = (t >= a) & (t <= b)
    aid = meta.get("injection_id", meta.get("injected_aid"))
    if aid not in (None, "", "Null", "null") and set(str(aid).upper()) - {"X"}:
        ok &= f.can_id == int(str(aid), 16)
    pat = str(meta.get("injection_data_str", meta.get("injection_data")) or "").upper()
    if pat and set(pat) - {"X"} and ok.any():
        idx = np.nonzero(ok)[0]
        hexd = [bytes(r).hex().upper() for r in f.data[idx]]
        good = np.array([all(c == "X" or c == h[j] for j, c in enumerate(pat[:16])) for h in hexd])
        ok = np.zeros(len(f), bool)
        ok[idx[good]] = True
    return ok


def _cached(path: Path, cache: Path | None) -> Frames:
    if cache is not None:
        p = cache / (path.stem + ".npz")
        if p.exists():
            z = np.load(p)
            return Frames(z["ts"], z["can_id"], z["dlc"], z["data"], z["injected"])
    f = read_log(path)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(p, ts=f.ts, can_id=f.can_id, dlc=f.dlc, data=f.data, injected=f.injected)
    return f


def load_segments(raw_dir: Path, cache: Path | None = None) -> list[Segment]:
    root = Path(raw_dir)
    if (root / "road").is_dir():
        root = root / "road"
    segs: list[Segment] = []
    amb = json.loads((root / "ambient" / "capture_metadata.json").read_text(encoding="utf-8"))
    for name in sorted(amb):
        f = _cached(root / "ambient" / f"{name}.log", cache)
        for s in _split(f, name, "normal", group=""):
            s.dyno = amb[name].get(
                "on_dyno"
            )  # 台架 True、上路 False；缺就是 None（--train-source dyno 會報錯）
            segs.append(s)
    att = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    for name in sorted(att):
        cat, masq = category(name)
        f = _cached(root / "attacks" / f"{name}.log", cache)
        f.injected = injected_mask(f, att[name], cat)
        kind = f"masq_{cat}" if masq else cat
        base = name[: -len("_masquerade")] if masq else name
        for s in _split(f, name, kind, group=base):
            s.skip_normal = masq
            s.dyno = att[name].get("on_dyno")
            segs.append(s)
    return segs


def _split(f: Frames, name: str, kind: str, group: str) -> list[Segment]:
    cuts = (np.nonzero(np.diff(f.ts) > MAX_GAP_S)[0] + 1).tolist()
    bounds = [0, *cuts, len(f)]
    out = []
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        part = f[a:b]
        gaps = same_id_gaps_ms(part.ts, part.can_id)
        s = Segment(f"{name}#{i}", kind, part, gaps, group=f"{group}#{i}" if group else "")
        s.skip_normal = False
        out.append(s)
    return out


def make_blocks(segs: list[Segment], seed: int = 0, scheme: str = "v1") -> list[dict]:
    """切塊、分組。scheme：v1（D37 替身）或 v2（D42），見模組說明。"""
    if scheme == "v2":
        return _make_blocks_v2(segs, seed)
    if scheme != "v1":
        raise ValueError(f"scheme 要是 {SPLITS} 之一，收到 {scheme!r}")
    return _make_blocks_v1(segs, seed)


def _normal_parts(n: int, rng: np.random.Generator) -> list[str]:
    """一段正常錄製的 n 塊：照比例四捨五入（Python round），排好後打亂。"""
    counts = {k: round(n * r) for k, r in RATIOS.items()}
    parts = []
    for k in ("public", "val", "test"):
        parts += [k] * counts[k]
    parts += ["local"] * (n - len(parts))
    return list(np.array(parts)[rng.permutation(n)])


def _block_ranges(idx: np.ndarray, n: int, si: int, parts: list[str]) -> list[dict]:
    starts = np.searchsorted(idx, np.arange(n), side="left")
    ends = np.searchsorted(idx, np.arange(n), side="right")
    return [
        {"seg": si, "start": int(starts[b]), "end": int(ends[b]), "part": str(parts[b])}
        for b in range(n)
        if ends[b] > starts[b]
    ]


def attack_file_parts(segs: list[Segment], seed: int = 0) -> dict[str, str]:
    """D42：攻擊錄製整檔分。回傳 {注入檔名: 組別}；偽裝版用同一個檔名查。"""
    rng = np.random.default_rng(seed)
    by_kind: dict[str, set[str]] = {}
    for s in segs:
        if s.kind == "normal" or s.kind.startswith("masq_"):
            continue
        by_kind.setdefault(s.kind, set()).add(s.group.rsplit("#", 1)[0])
    out = {}
    for kind in sorted(by_kind):
        files = sorted(by_kind[kind])
        order = [files[i] for i in rng.permutation(len(files))]
        parts = (["test", "public", "val"] + ["test"] * len(files))[: len(files)]
        out.update(zip(order, parts, strict=True))
    return out


def _make_blocks_v2(segs: list[Segment], seed: int = 0) -> list[dict]:
    """正常錄製每段 15 秒一塊照比例分；攻擊錄製整段一塊、照 attack_file_parts 整檔分。"""
    rng = np.random.default_rng(seed)
    files = attack_file_parts(segs, seed)
    blocks = []
    for si, s in enumerate(segs):
        if s.kind == "normal":
            t = s.frames.ts - s.frames.ts[0]
            idx = np.floor(t / BLOCK_S_V2).astype(np.int64)
            n = int(idx[-1]) + 1
            blocks += _block_ranges(idx, n, si, _normal_parts(n, rng))
        else:
            part = files[s.group.rsplit("#", 1)[0]]
            blocks.append({"seg": si, "start": 0, "end": len(s.frames), "part": part})
    return blocks


def _make_blocks_v1(segs: list[Segment], seed: int = 0) -> list[dict]:
    """正常錄製每段各自分；攻擊錄製同一種攻擊的塊合在一起分（見模組說明）。"""
    rng = np.random.default_rng(seed)
    nblocks = []
    for s in segs:
        t = s.frames.ts - s.frames.ts[0]
        nblocks.append(np.floor(t / BLOCK_S).astype(np.int64))
    assign: dict[tuple[str, int], str] = {}
    by_cat: dict[str, list[tuple[str, int]]] = {}
    for s, idx in zip(segs, nblocks, strict=True):
        if s.kind == "normal" or s.kind.startswith("masq_"):
            continue
        hit = set(np.unique(idx[s.frames.injected]).tolist())
        for k in range(int(idx[-1]) + 1):
            # 有注入報文的塊才保證各組都有；攻擊錄製裡沒有注入的塊照比例分
            by_cat.setdefault(s.kind if k in hit else "_clean", []).append((s.group, k))
    for cat in sorted(by_cat):
        units = by_cat[cat]
        n = len(units)
        want = {k: round(n * r) for k, r in RATIOS.items()}
        for k, need in (("test", 1), ("public", 2), ("val", 3)):
            if n >= need and cat != "_clean":
                want[k] = max(want[k], 1)
        parts = []
        for k in ("test", "public", "val"):
            parts += [k] * want[k]
        parts = (parts + ["local"] * n)[:n]
        for u, p in zip([units[i] for i in rng.permutation(n)], parts, strict=True):
            assign[u] = p
    blocks = []
    for si, (s, idx) in enumerate(zip(segs, nblocks, strict=True)):
        n = int(idx[-1]) + 1
        if s.kind == "normal":
            counts = {k: round(n * r) for k, r in RATIOS.items()}
            parts = []
            for k in ("public", "val", "test"):
                parts += [k] * counts[k]
            parts += ["local"] * (n - len(parts))
            parts = list(np.array(parts)[rng.permutation(n)])
        else:
            parts = [assign.get((s.group, k), "local") for k in range(n)]
        starts = np.searchsorted(idx, np.arange(n), side="left")
        ends = np.searchsorted(idx, np.arange(n), side="right")
        for b in range(n):
            if ends[b] > starts[b]:
                blocks.append(
                    {"seg": si, "start": int(starts[b]), "end": int(ends[b]), "part": str(parts[b])}
                )
    return blocks


def make_windows(segs: list[Segment], blocks: list[dict], size: int) -> np.ndarray:
    """同 dataset.make_windows；偽裝版的正常窗口跟注入版重複，不用。"""
    from canfl.teacher.dataset import make_windows as mw

    w = mw(segs, blocks, size, labels=LABELS)
    skip = np.array([getattr(segs[int(s)], "skip_normal", False) for s in w["seg"]])
    return w[~(skip & (w["label"] == 0))]
