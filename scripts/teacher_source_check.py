"""老師的分數按來源片段比較（2.2-7 補充）：驗證組沒有 normal-0 的塊，看各片段正常窗口的分數差多少。

筆電：PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \
    scripts/teacher_source_check.py <原始檔目錄> <frames 快取目錄> <scores.npz> <輸出 json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from canfl.teacher import dataset

segs = dataset.load_segments(Path(sys.argv[1]), cache=Path(sys.argv[2]))
blocks = dataset.make_blocks(segs, seed=0)
wins = dataset.make_windows(segs, blocks, 128)
z = np.load(sys.argv[3])
test, lab = z["test"], z["labels"]
src = np.array([segs[int(w["seg"])].name for w in wins[test]])
out = {}
for agg in ("s_mean", "s_top"):
    s = z[agg]
    v = z[agg.replace("s_", "v_")]
    thr = np.percentile(v, 99)
    r = {"val_normal_p50": float(np.median(v)), "val_normal_p99": float(thr)}
    for name in np.unique(src[lab == 0]):
        m = (lab == 0) & (src == name)
        r[name] = {"p50": float(np.median(s[m])), "p99": float(np.percentile(s[m], 99))}
    att = lab != 0
    m0 = ((lab == 0) & (src == "normal-0")) | att
    r["auc_attacks_vs_normal0_only"] = float(roc_auc_score(att[m0], s[m0]))
    m1 = ((lab == 0) & (src != "normal-0")) | att
    r["auc_attacks_vs_attackfile_normals"] = float(roc_auc_score(att[m1], s[m1]))
    out[agg] = r
Path(sys.argv[4]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print("ok")
