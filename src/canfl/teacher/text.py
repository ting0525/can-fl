"""老師的輸入（2.2-1）：把報文序列寫成十六進位文字，給 ModernBERT、BERT 原本的斷詞器讀。

做法照 D32、D34：

- 一條報文寫成 `<ID> <位元組…> <間隔>`，例如 `0350 05 28 84 66 6d 00 00 a2 10`。ID 寫 4 位
  十六進位（跟 Car-Hacking 原始檔一樣），位元組照 DLC 有幾個寫幾個（Car-Hacking 有 DLC 2、5
  的報文，不補 0）。
- 間隔是同一個 ID 跟上一次出現的時間差，四捨五入成整數毫秒；這個 ID 第一次出現寫 `new`。
  依據：Song、Kim、Kim（ICOIN 2016）用同一個 ID 的間隔偵測注入。2.2-5 的敏感度檢查會改成
  0.1 毫秒（`decimals=1`）。
- 欄位消融（D38）：`fields` 選要寫哪些欄位，i＝ID、b＝位元組、g＝間隔；預設 `ibg` 全寫，
  `ib` 拿掉間隔、`ig` 拿掉位元組、`i` 只寫 ID。ID 一定要寫。
- 一個窗口 128 條報文，報文之間用換行接起來。BERT 一次只讀得下約 40 條，窗口切成 4 段、
  每段 32 條（`segments`）。

只用 numpy。輸入是 §1 報文檔的欄位；1.1 做好之前，由 `poc_frames` 直接讀原始檔（D33 的假對方）。
"""

from dataclasses import dataclass

import numpy as np

WINDOW = 128
BERT_SEGMENTS = 4
NEW = "new"
FIELDS = ("ibg", "ib", "ig", "i")


@dataclass
class Frames:
    """§1 報文檔的欄位（1.1 定稿前的版本）。"""

    ts: np.ndarray  # 秒，float64
    can_id: np.ndarray  # uint16
    dlc: np.ndarray  # uint8
    data: np.ndarray  # [N, 8] uint8，DLC 以外補 0
    injected: np.ndarray  # bool，True 是注入的報文

    def __len__(self) -> int:
        return len(self.ts)

    def __getitem__(self, s: slice) -> "Frames":
        return Frames(self.ts[s], self.can_id[s], self.dlc[s], self.data[s], self.injected[s])


def same_id_gaps_ms(ts: np.ndarray, can_id: np.ndarray) -> np.ndarray:
    """每條報文跟同一個 ID 上一次出現的間隔（毫秒）；這個 ID 第一次出現是 NaN。

    要用整段錄製算，不要只用一個窗口：窗口裡第一次出現的 ID，前一次通常在上一個窗口。
    """
    ts = np.asarray(ts, np.float64)
    can_id = np.asarray(can_id)
    order = np.argsort(can_id, kind="stable")  # 同一個 ID 內維持時間順序
    sid, st = can_id[order], ts[order]
    d = np.empty(len(ts))
    if len(ts):
        d[0] = np.nan
        d[1:] = np.diff(st) * 1000.0
        d[1:][sid[1:] != sid[:-1]] = np.nan
    gaps = np.empty_like(d)
    gaps[order] = d
    return gaps


def gap_token(gap_ms: float, decimals: int = 0) -> str:
    """間隔寫成文字：四捨五入（0.5 進位）到整數毫秒，或到 `decimals` 位小數；NaN 寫 new。"""
    if np.isnan(gap_ms):
        return NEW
    if decimals == 0:
        return str(int(np.floor(gap_ms + 0.5)))
    scale = 10**decimals
    return f"{np.floor(gap_ms * scale + 0.5) / scale:.{decimals}f}"


def message_text(
    can_id: int, dlc: int, data: np.ndarray, gap_ms: float, decimals: int = 0, fields: str = "ibg"
) -> str:
    if fields not in FIELDS:
        raise ValueError(f"fields 要是 {FIELDS} 之一，收到 {fields!r}")
    parts = [f"{int(can_id):04x}"]
    if "b" in fields:
        parts += [f"{int(b):02x}" for b in data[: int(dlc)]]
    if "g" in fields:
        parts.append(gap_token(gap_ms, decimals))
    return " ".join(parts)


def lines(
    frames: Frames,
    gaps: np.ndarray | None = None,
    decimals: int = 0,
    idx: np.ndarray | None = None,
    fields: str = "ibg",
) -> list[str]:
    """把報文寫成一行一條的文字。

    `gaps` 不給就用 `frames` 整段算；只要其中幾條時用 `idx`（間隔仍照整段算）。
    """
    if gaps is None:
        gaps = same_id_gaps_ms(frames.ts, frames.can_id)
    rows = range(len(frames)) if idx is None else np.asarray(idx).tolist()
    return [
        message_text(frames.can_id[k], frames.dlc[k], frames.data[k], gaps[k], decimals, fields)
        for k in rows
    ]


def window_starts(n: int, size: int = WINDOW, stride: int | None = None) -> np.ndarray:
    """窗口的起點；預設不重疊（stride＝size），最後湊不滿一個窗口的報文不用。"""
    stride = size if stride is None else stride
    if n < size:
        return np.zeros(0, np.int64)
    return np.arange(0, n - size + 1, stride, dtype=np.int64)


def window_text(msg_lines: list[str]) -> str:
    return "\n".join(msg_lines)


def segments(msg_lines: list[str], parts: int = BERT_SEGMENTS) -> list[str]:
    """把一個窗口切成 `parts` 段給 BERT（D34：128 條切 4 段、每段 32 條）。"""
    if len(msg_lines) % parts:
        raise ValueError(f"{len(msg_lines)} 條報文不能平均切成 {parts} 段")
    k = len(msg_lines) // parts
    return [window_text(msg_lines[i : i + k]) for i in range(0, len(msg_lines), k)]
