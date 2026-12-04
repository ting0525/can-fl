"""2.2-14 篩選實驗用的小函式（只用 numpy，筆電也能測）。

規則在看結果前寫在 `docs/steps/2.2-14-screening.md`，依據是 `docs/advisor-review-2026-11-16.md`。

- 選 checkpoint 的 300 個正常窗口改成按錄製分層抽（原本取排序後的前 300 個，全是台架）。
- 錄製隔離：用固定種子從正常錄製挑 1 個上路、2 個台架當測試，另 1 個台架當校準，整檔不進訓練。
- 分數變體：報文分數用負對數機率（NLL）或 1－平均最大預測機率（confidence，受 LAnoBERT 的
  predictive probability 啟發）；窗口分數取最高 k 條報文的平均，可選擇不計 ROAD 的填充報文
  （ID 0xFFF、8 個位元組全 0，Verma 2024 §4.2）。
- 開發集指標：門檻取開發集正常窗口的第 99 百分位，各類攻擊偵測率的平均（macro TPR）；
  各類攻擊對正常的 AUROC 平均（macro AUROC）。
"""

import zlib

import numpy as np

FILLER_ID = 0xFFF
MIN_HOLDOUT_S = 120.0  # 錄製隔離只挑至少 2 分鐘的錄製，才有 2 分鐘可評


def recording(seg_name: str) -> str:
    """片段名稱 `ambient_dyno_drive_basic_long#0` → 錄製名稱。"""
    return seg_name.rsplit("#", 1)[0]


def strat_pick(idx: np.ndarray, groups: np.ndarray, n: int, seed: int = 11) -> np.ndarray:
    """從 idx 按 groups 的比例分層抽 n 個（最大餘數法分配名額，組內隨機），回傳排序後的索引。"""
    idx, groups = np.asarray(idx), np.asarray(groups)
    if n >= len(idx):
        return np.sort(idx)
    names, counts = np.unique(groups, return_counts=True)
    quota = counts / counts.sum() * n
    take = np.floor(quota).astype(int)
    rest = n - take.sum()
    order = np.argsort(-(quota - take), kind="stable")
    take[order[:rest]] += 1
    rng = np.random.default_rng(seed)
    out = [
        rng.choice(idx[groups == g], size=k, replace=False)
        for g, k in zip(names, take, strict=True)
    ]
    return np.sort(np.concatenate(out))


def part_sample(rec: np.ndarray, part: np.ndarray, normal: np.ndarray, rec_name: str,
                part_name: str, max_n: int) -> np.ndarray:
    """某段錄製在某一組（test、local…）的正常窗口，最多抽 max_n 個，照索引排好（2.2-18）。

    抽樣的種子只由錄製和組別決定，所以不同老師、不同的錄製清單都會抽到同一批窗口，可以配對比較。
    """
    idx = np.nonzero(normal & (rec == rec_name) & (part == part_name))[0]
    if not len(idx):
        raise SystemExit(f"找不到錄製 {rec_name} 在 {part_name} 組的正常窗口")
    if max_n and len(idx) > max_n:
        seed = zlib.crc32(f"{rec_name}/{part_name}".encode())
        idx = np.sort(np.random.default_rng(seed).choice(idx, size=max_n, replace=False))
    return idx


def holdout_choice(durations: dict[str, float], dyno: dict[str, bool], seed: int = 0) -> dict:
    """挑錄製隔離的檔：上路 1 個、台架 2 個當測試，另 1 個台架當校準；只挑至少 2 分鐘的錄製。"""
    ok = sorted(r for r, d in durations.items() if d >= MIN_HOLDOUT_S)
    road = [r for r in ok if not dyno[r]]
    bench = [r for r in ok if dyno[r]]
    rng = np.random.default_rng(seed)
    road_test = str(rng.choice(road))
    perm = [str(x) for x in rng.permutation(bench)]
    return {"test": sorted([road_test, *perm[:2]]), "cal": perm[2]}


def is_filler(can_id: np.ndarray, data: np.ndarray) -> np.ndarray:
    """ROAD 匿名化的填充報文：ID 0xFFF、8 個位元組全 0。"""
    return (np.asarray(can_id) == FILLER_ID) & ~np.asarray(data).any(axis=-1)


def window_scores(msg: np.ndarray, drop: np.ndarray | None = None, k: int = 5) -> np.ndarray:
    """每個窗口取分數最高 k 條報文的平均。drop 為 True 的報文不計；有效報文不足 k 條時取全部有效的，
    一條都沒有時是 NaN（另報 coverage，不當成正常）。"""
    m = np.array(msg, float)
    if drop is not None:
        m[np.asarray(drop, bool)] = np.nan
    valid = ~np.isnan(m)
    n = valid.sum(1)
    s = np.sort(np.where(valid, m, -np.inf), axis=1)[:, ::-1][:, :k]
    s = np.where(np.isfinite(s), s, 0.0)
    keff = np.minimum(n, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(keff > 0, s.sum(1) / np.maximum(keff, 1), np.nan)


def _auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Mann–Whitney 的 AUROC（同分算一半）。"""
    x = np.concatenate([neg, pos])
    r = np.empty(len(x))
    order = np.argsort(x, kind="mergesort")
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # 同分取平均名次
        tie = x == v
        if tie.sum() > 1:
            r[tie] = r[tie].mean()
    return float((r[len(neg) :].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def dev_metrics(normal, attack, labels, names: dict, q: float = 99.0) -> dict:
    """開發集指標：門檻＝正常窗口第 q 百分位；各類偵測率、AUROC 和它們的平均。NaN 分數不計。"""
    normal = np.asarray(normal, float)
    attack = np.asarray(attack, float)
    labels = np.asarray(labels)
    nn = normal[~np.isnan(normal)]
    thr = float(np.percentile(nn, q))
    per = {}
    for lab, name in names.items():
        a = attack[(labels == lab) & ~np.isnan(attack)]
        if len(a):
            per[name] = {"n": int(len(a)), "tpr": float((a > thr).mean()), "auc": _auc(nn, a)}
    tprs = [v["tpr"] for v in per.values()]
    aucs = [v["auc"] for v in per.values()]
    no_acc = [v for k, v in per.items() if k != "accelerator"]
    return {
        "threshold": thr,
        "normal_fpr": float((nn > thr).mean()),
        "coverage": float((~np.isnan(normal)).mean()),
        "macro_tpr": float(np.mean(tprs)),
        "macro_auc": float(np.mean(aucs)),
        "macro_tpr_no_accel": float(np.mean([v["tpr"] for v in no_acc])),
        "macro_auc_no_accel": float(np.mean([v["auc"] for v in no_acc])),
        "per_class": per,
    }
