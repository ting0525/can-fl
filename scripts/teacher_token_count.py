"""2.2-1：量老師的輸入寫成文字後有幾個詞元，以及同一個 ID 的間隔在正常和注入報文上的分布。

筆電可以跑（第一次要連網下載兩個斷詞器）：

    PYTHONPATH=src uvx --python 3.11 --with numpy --with tokenizers \\
        python scripts/teacher_token_count.py C:/Users/asd45/data/can-fl/raw/car-hacking \\
        results/2.2-1-tokens.json

每個檔平均挑 200 個不重疊的 128 條窗口（間隔照整個檔算），用 ModernBERT-base 和
bert-base-uncased 原本的斷詞器數詞元；BERT 另外數切成 4 段、每段 32 條之後每段幾個詞元。
窗口和段的詞元數含開頭、結尾的特殊詞元。
"""

import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from canfl.teacher import poc_frames
from canfl.teacher.text import WINDOW, lines, same_id_gaps_ms, segments, window_starts, window_text

N_WIN = 200
TOKENIZERS = {
    "ModernBERT-base": "answerdotai/ModernBERT-base",
    "bert-base-uncased": "bert-base-uncased",
}
LIMITS = {"ModernBERT-base": 8192, "bert-base-uncased": 512}


def stats(xs) -> dict:
    xs = np.asarray(xs, float)
    return {
        "mean": round(float(xs.mean()), 1),
        "p99": float(np.percentile(xs, 99)),
        "max": int(xs.max()),
    }


def gap_stats(g: np.ndarray) -> dict:
    ok = g[~np.isnan(g)]
    out = {"n": int(len(g)), "new_share": round(float(np.isnan(g).mean()), 4)}
    if len(ok):
        out["gap_ms_p10_p50_p90"] = [float(np.percentile(ok, p)) for p in (10, 50, 90)]
        out["gap_le_1ms_share"] = round(float((ok <= 1).mean()), 4)
    return out


def count(f, gaps, pick, tk, name, decimals) -> dict:
    per_msg, per_win, per_seg = [], [], []
    for s in pick:
        ls = lines(f, gaps, decimals, idx=np.arange(s, s + WINDOW))
        per_msg += [len(e.ids) for e in tk.encode_batch(ls, add_special_tokens=False)]
        per_win.append(len(tk.encode(window_text(ls)).ids))
        if name.startswith("bert"):
            per_seg += [len(e.ids) for e in tk.encode_batch(segments(ls))]
    r = {"per_message": stats(per_msg), "per_window_128": stats(per_win)}
    r["windows_over_limit"] = int(sum(x > LIMITS[name] for x in per_win))
    if per_seg:
        r["per_segment_32"] = stats(per_seg)
        r["segments_over_512"] = int(sum(x > 512 for x in per_seg))
    return r


def main(raw_dir: str, out: str) -> None:
    toks = {k: Tokenizer.from_pretrained(v) for k, v in TOKENIZERS.items()}
    res = {"window": WINDOW, "windows_sampled_per_file": N_WIN, "files": {}}
    for kind in poc_frames.FILES:
        f = poc_frames.read(Path(raw_dir), kind)
        gaps = same_id_gaps_ms(f.ts, f.can_id)
        rounded = np.floor(gaps + 0.5)
        starts = window_starts(len(f))
        pick = starts[np.linspace(0, len(starts) - 1, N_WIN).astype(int)]
        r = {
            "messages": len(f),
            "ids": int(len(np.unique(f.can_id))),
            "dlc_lt_8_share": round(float((f.dlc < 8).mean()), 4),
            "windows": len(starts),
            "gaps_normal_msgs": gap_stats(rounded[~f.injected]),
        }
        if f.injected.any():
            r["gaps_injected_msgs"] = gap_stats(rounded[f.injected])
        for name, tk in toks.items():
            r[name] = count(f, gaps, pick, tk, name, 0)
        r["ModernBERT-base (0.1 ms)"] = count(
            f, gaps, pick, toks["ModernBERT-base"], "ModernBERT-base", 1
        )
        res["files"][kind] = r
        print(kind, json.dumps(r, ensure_ascii=False), flush=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
