"""2.2-13（D42）稽核建議的敏感度：拿掉貼著別組邊界的測試窗口，看成績變不變。

v2 正常錄製 15 秒一塊，相鄰窗口被分到不同組的有 418 對（0.195%）。測試組裡如果有窗口的前一個或
後一個窗口在別組（例如公開組，老師學過），它可能沾到洩漏。這裡把這些窗口從測試集拿掉，用同一批分數
（scores.npz，不重打分）重算 AUC 和誤報率。

用法（筆電）：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
      python scripts/teacher_road_v2_purge.py <frames 快取> results/teacher-road-v2 v2-amb-seg4-s0 …
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from canfl.teacher import road
from canfl.teacher.text import WINDOW

RAW = Path.home() / "data" / "can-fl" / "raw" / "road"


def main(cache: str, res: str, *names: str) -> None:
    segs = road.load_segments(RAW, cache=Path(cache))
    blocks = road.make_blocks(segs, seed=0, scheme="v2")
    wins = road.make_windows(segs, blocks, WINDOW)
    # 每個窗口在同一段裡的前一個、後一個窗口（照起點排序；跨塊時起點不一定差 128）是不是在別組
    order = np.lexsort((wins["start"], wins["seg"]))
    edge = np.zeros(len(wins), bool)
    same = wins["seg"][order][1:] == wins["seg"][order][:-1]
    diff = same & (wins["part"][order][1:] != wins["part"][order][:-1])
    edge[order[1:][diff]] = True
    edge[order[:-1][diff]] = True
    out = {"edge_windows_total": int(edge.sum()), "runs": {}}
    for name in names:
        z = np.load(Path(res) / name / "scores.npz")
        thr = json.loads((Path(res) / name / "metrics.json").read_text(encoding="utf-8"))["top5"][
            "threshold"
        ]
        test, s, lab = z["test"], z["s_top"], z["labels"]
        y = (lab > 0).astype(int)
        keep = ~edge[test]
        r = {
            "test_windows": int(len(test)),
            "edge_test_windows": int((~keep).sum()),
            "edge_test_normal": int(((~keep) & (y == 0)).sum()),
            "auc_all": float(roc_auc_score(y, s)),
            "auc_purged": float(roc_auc_score(y[keep], s[keep])),
            "fpr_all": float((s[y == 0] > thr).mean()),
            "fpr_purged": float((s[keep & (y == 0)] > thr).mean()),
        }
        out["runs"][name] = r
        print(name, r)
    (Path(res) / "purge.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
