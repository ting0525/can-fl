"""2.2-13（D42）：用全部 29 個攻擊錄製評估 v2 老師（不只測試組那 1 個檔）。

老師只用正常錄製訓練（--train-source ambient），沒看過任何攻擊窗口；驗證組的攻擊窗口
也只拿來挑設定（窗口分數取前 5 條平均，D37 已定）。所以每種攻擊的 3 個檔都可以當考卷，
跟 Blevins 2021、Moriano 2022／2026「攻擊錄製整檔評估」一樣，比只看抽到測試組的那 1 個檔穩
（v2 的測試組裡 Fuzzing 只有 13 個攻擊窗口）。

- 攻擊窗口：run capture 存的每條報文分數（runs/<名稱>/capture-nll/*.npz），照 v2 的切法
  每 128 條一個窗口（攻擊錄製整段一塊，從 0 開始），窗口分數＝前 5 條平均，有一條注入就算攻擊。
  這些窗口跟評估集的窗口一模一樣。
- 正常窗口：同一個老師在測試集打的 1,000 個正常窗口（scores.npz），門檻照舊
  （驗證組正常窗口第 99 百分位）。
- Accelerator 沒有注入報文、沒有整段打分（D40），不在這裡。

用法（筆電）：
  HOST=fl-fleet bash scripts/teacher_fetch_capture.sh v2-amb-seg4-s0 v2-amb-seg4-s1 v2-amb-seg4-s2
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \
      python scripts/teacher_road_v2_allfiles.py ~/data/can-fl/teacher-road/runs \
      results/teacher-road-v2 v2-amb-seg4-s0 v2-amb-seg4-s1 v2-amb-seg4-s2
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

WIN, TOP = 128, 5


def windows(nll: np.ndarray, inj: np.ndarray):
    starts = range(0, len(nll) - WIN + 1, WIN)
    score = [np.sort(np.nan_to_num(nll[s : s + WIN], nan=-np.inf))[-TOP:].mean() for s in starts]
    label = [bool(inj[s : s + WIN].any()) for s in starts]
    return np.array(score), np.array(label)


def kind_of(stem: str) -> tuple[str, str]:
    """capture-nll 檔名（片段名稱，# 換成 _）→ (攻擊種類, 注入檔名)。"""
    base = stem.rsplit("_", 1)[0]
    masq = base.endswith("_masquerade")
    file = base[: -len("_masquerade")] if masq else base
    kind = file.split("_attack")[0]
    return ("masq_" + kind if masq else kind), file


def main(runs: str, res: str, *names: str) -> None:
    res_dir = Path(res)
    part = json.loads((res_dir / "split-stats.json").read_text(encoding="utf-8"))["v2"][
        "attack_files"
    ]
    for name in names:
        z = np.load(res_dir / name / "scores.npz")
        thr = json.loads((res_dir / name / "metrics.json").read_text(encoding="utf-8"))["top5"][
            "threshold"
        ]
        neg = z["s_top"][z["labels"] == 0]
        pos: dict[str, list] = {}
        per_file = {}
        for f in sorted((Path(runs) / name / "capture-nll").glob("*.npz")):
            d = np.load(f)
            s, y = windows(d["nll"], d["injected"])
            kind, file = kind_of(f.stem)
            pos.setdefault(kind, []).append(s[y])
            per_file[f.stem] = {
                "kind": kind,
                "part": part[file],
                "attack_windows": int(y.sum()),
                "auc_vs_test_normal": float(
                    roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(y.sum())], np.r_[neg, s[y]])
                )
                if y.any()
                else None,
                "recall": float((s[y] > thr).mean()) if y.any() else None,
            }
        by_kind = {}
        for kind, xs in sorted(pos.items()):
            p = np.concatenate(xs)
            by_kind[kind] = {
                "files": len(xs),
                "attack_windows": int(len(p)),
                "auc": float(
                    roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(p))], np.r_[neg, p])
                ),
                "recall": float((p > thr).mean()),
            }
        allp = np.concatenate([np.concatenate(v) for v in pos.values()])
        out = {
            "name": name,
            "rule": "攻擊窗口＝29 個攻擊錄製的 v2 窗口；正常窗口＝測試集 1,000 個；前 5 條平均",
            "threshold": thr,
            "normal_windows": int(len(neg)),
            "fpr": float((neg > thr).mean()),
            "auc_all": float(
                roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(allp))], np.r_[neg, allp])
            ),
            "by_kind": by_kind,
            "per_file": per_file,
        }
        (res_dir / f"allfiles-{name}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(name, round(out["auc_all"], 4), {k: round(v["auc"], 3) for k, v in by_kind.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
