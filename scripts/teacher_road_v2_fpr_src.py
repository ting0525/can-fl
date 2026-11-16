"""2.2-13（D42）：v2 老師的誤報從哪裡來 → results/teacher-road-v2/fpr-src.json。

測試組誤報率（1.33%）比名目的 1% 高。這裡把驗證組、測試組的正常窗口按來源（台架／上路）和錄音拆開：
- 驗證組（定門檻的 1,000 個）裡台架、上路各幾個，各自在門檻上的誤報率、各自的第 99 百分位；
- 測試組誤報的窗口來自哪些錄音。
只用存好的分數（scores.npz 的 val、test 是窗口編號），不重打分。

用法（筆電）：
  PYTHONPATH=src uvx --python 3.11 --with numpy \\
      python scripts/teacher_road_v2_fpr_src.py <frames 快取> results/teacher-road-v2 \\
      v2-amb-seg4-s0 …
"""

import json
import sys
from pathlib import Path

import numpy as np

from canfl.teacher import road
from canfl.teacher.text import WINDOW

RAW = Path.home() / "data" / "can-fl" / "raw" / "road"


def main(cache: str, res: str, *names: str) -> None:
    segs = road.load_segments(RAW, cache=Path(cache))
    wins = road.make_windows(segs, road.make_blocks(segs, seed=0, scheme="v2"), WINDOW)

    def kind(s: road.Segment) -> str:
        if s.name.startswith("ambient_highway"):
            return "road"
        return "dyno" if s.kind == "normal" else "att"

    src = np.array([kind(s) for s in segs])
    rec = np.array([s.name.rsplit("#", 1)[0] for s in segs])
    out = {}
    for name in names:
        r = Path(res) / name
        z = np.load(r / "scores.npz")
        thr = json.loads((r / "metrics.json").read_text(encoding="utf-8"))["top5"]["threshold"]
        vs, ts = src[wins["seg"][z["val"]]], src[wins["seg"][z["test"]]]
        v, s, y = z["v_top"], z["s_top"], z["labels"] > 0
        ks = ("dyno", "road")
        fp = (s > thr) & ~y
        fpf = rec[wins["seg"][z["test"][fp]]]
        out[name] = {
            "threshold": thr,
            "val_n": {k: int((vs == k).sum()) for k in ks},
            "val_p99": {k: float(np.quantile(v[vs == k], 0.99)) for k in ks},
            "val_fpr_at_thr": {k: float((v[vs == k] > thr).mean()) for k in ks},
            "test_n": {k: int(((ts == k) & ~y).sum()) for k in ks},
            "test_fpr": {k: float((s[(ts == k) & ~y] > thr).mean()) for k in ks},
            "test_fp_by_recording": {f: int((fpf == f).sum()) for f in sorted(set(fpf))},
        }
        print(name, {k: out[name][k] for k in ("val_n", "val_fpr_at_thr", "test_fpr")})
    p = Path(res) / "fpr-src.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
