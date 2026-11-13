"""ROAD 老師的補充分析（2.2-9）：攻擊窗口對兩種正常窗口的 AUC。

一種是同一段攻擊錄製裡的正常窗口，一種是正常錄製（ambient）的窗口。不同錄製（駕駛情境）的正常分數
本來就有高有低，會拉低整體 AUC；同一段錄製裡比較，比較接近每台車用自己的正常資料定基準的情況。
筆電跑（ROAD 原始檔和快取要在本機）：

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \
        python scripts/teacher_road_check.py <ROAD 原始檔目錄> <快取目錄> results/teacher-road
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from canfl.teacher import road


def recording(seg_name: str) -> str:
    """段名 → 錄製名：去掉 `#i` 和 `_masquerade`。"""
    return seg_name.split("#")[0].removesuffix("_masquerade")


def main(raw, cache, res):
    segs = road.load_segments(Path(raw), cache=Path(cache))
    blocks = road.make_blocks(segs, seed=0)
    wins = road.make_windows(segs, blocks, 128)
    for d in sorted(Path(res).iterdir()):
        z = d / "scores.npz"
        if not z.exists():
            continue
        s = np.load(z)
        lab = s["labels"]
        src = np.array([segs[int(w["seg"])].kind for w in wins[s["test"]]])
        amb = (lab == 0) & (src == "normal")
        cap = (lab == 0) & (src != "normal")
        att = lab != 0
        out = {}
        for agg in ("s_mean", "s_top", "s_max"):
            v = s[agg]
            out[agg[2:]] = {
                "auc_vs_attack_capture_normals": float(
                    roc_auc_score(
                        np.r_[np.zeros(cap.sum()), np.ones(att.sum())], np.r_[v[cap], v[att]]
                    )
                ),
                "auc_vs_ambient_normals": float(
                    roc_auc_score(
                        np.r_[np.zeros(amb.sum()), np.ones(att.sum())], np.r_[v[amb], v[att]]
                    )
                ),
                "n_attack_capture_normals": int(cap.sum()),
                "n_ambient_normals": int(amb.sum()),
            }
        # 每種攻擊：攻擊窗口對同一段錄製的正常窗口（偽裝版跟注入版是同一段錄製）
        base = np.array([recording(segs[int(w["seg"])].name) for w in wins[s["test"]]])
        for agg in ("s_mean", "s_top"):
            v = s[agg]
            by = {}
            for k, name in road.ATTACKS.items():
                a = lab == k
                n = (lab == 0) & np.isin(base, np.unique(base[a]))
                if a.sum() and n.sum():
                    y = np.r_[np.zeros(n.sum()), np.ones(a.sum())]
                    by[name] = {
                        "auc": float(roc_auc_score(y, np.r_[v[n], v[a]])),
                        "n_normal": int(n.sum()),
                        "n_attack": int(a.sum()),
                    }
            out[agg[2:]]["by_attack_same_recording"] = by
        (d / "capture-check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(
            d.name,
            {k: round(v["auc_vs_attack_capture_normals"], 3) for k, v in out.items()},
            {k: round(v["auc_vs_ambient_normals"], 3) for k, v in out.items()},
        )


if __name__ == "__main__":
    main(*sys.argv[1:4])
