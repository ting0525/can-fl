"""2.2-18 實驗 A：攻擊錄製「攻擊開始前」的正常時段＝老師沒看過的行程（事前登記：
docs/steps/2.2-18-recording-holdout.md）。

用 2.2-17 已經算好的整段逐條分數（現在的老師 3 個種子），不用 GPU：
- 乾淨窗口：16 段注入錄製（不含偽裝版、Accelerator）裡，跟 E3 一樣從頭切 128 條一窗，
  窗口裡沒有注入報文、而且最後一條報文比注入開始早至少 1 秒。
- A1：乾淨窗口的誤報率 − 測試正常窗口（看過的錄製）的誤報率；門檻是各種子的校準 q99。
- A2：29 個攻擊檔，每個檔「攻擊窗 vs 測試正常窗」的 AUROC（＝E3）減「攻擊窗 vs 同一段錄製
  自己的乾淨窗」的 AUROC，再對檔平均。
- bootstrap 2,000 次（種子 20261204）：攻擊錄製以「同一段行程」（注入版＋偽裝版）為單位重抽，
  測試正常窗以錄製為單位重抽；同一次抽樣用在 3 個種子，取 3 種子的平均。

用法：
  PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn python \\
      scripts/recording_holdout_a.py <ROAD 原始資料> <frames 快取> <runs> <輸出資料夾>
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from canfl.teacher import road

HERE = Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")
allfiles = _module("teacher_road_v2_allfiles")

CUR = ev.GROUPS["current"]
MARGIN_S = 1.0  # 乾淨窗口的最後一條報文要比注入開始早至少 1 秒
MIN_CLEAN = 20  # 乾淨窗口少於 20 個的檔不算 A2
B, SEED = 2000, 20261204
LIMIT = {"a1": 0.01, "a2": 0.01}  # 誤報率差 1 個百分點；AUROC 差 0.01


def verdict(point, hi, limit):
    if point > limit:
        return "不通過"
    return "通過" if hi <= limit else "不確定"


def capture_windows(segs, meta, run_dir):
    """每個攻擊檔：(窗口分數, 是不是攻擊窗, 是不是乾淨窗)。檔名去掉 #片段。"""
    t0 = {}
    for s in segs:
        if s.kind != "normal":
            f = s.name.split("#")[0]
            t0[f] = min(t0.get(f, np.inf), float(s.frames.ts[0]))
    out = {}
    for s in segs:
        f = s.name.split("#")[0]
        if s.kind == "normal" or f.startswith("accelerator"):
            continue
        if run_dir is None:  # 只數窗口
            nll = np.zeros(len(s.frames))
        else:
            p = run_dir / "capture-nll" / f"{s.name.replace('#', '_')}.npz"
            z = np.load(p)
            assert len(z["nll"]) == len(s.frames), p
            assert (z["injected"] == s.frames.injected).all(), p
            nll = z["nll"]
        score, att = allfiles.windows(nll, s.frames.injected)
        ends = s.frames.ts[np.arange(len(score)) * allfiles.WIN + allfiles.WIN - 1] - t0[f]
        start = meta[f]["injection_interval"][0]
        clean = ~att & (ends < start - MARGIN_S)
        prev = out.get(f)
        if prev:  # 同一個檔被空檔切成幾個片段：接起來
            parts = zip(prev, (score, att, clean), strict=True)
            score, att, clean = (np.r_[a, b] for a, b in parts)
        out[f] = (score, att, clean)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--counts", action="store_true", help="只數窗口（不讀分數），登記前檢查用")
    a = ap.parse_args()
    segs = road.load_segments(Path(a.raw), cache=Path(a.cache))
    root = Path(a.raw) / "road" if (Path(a.raw) / "road").is_dir() else Path(a.raw)
    meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    if a.counts:
        caps = capture_windows(segs, meta, None)
        for f, (_, att, clean) in sorted(caps.items()):
            print(f"{f:50s} 乾淨 {int(clean.sum()):5d}  攻擊 {int(att.sum()):5d}")
        inj = [f for f in caps if not f.endswith("_masquerade")]
        print("A1 乾淨窗口合計", int(sum(caps[f][2].sum() for f in inj)))
        return

    seeds = []
    for name in CUR:
        m = ev.Model(a.runs, name)
        t = m.sets["test"]
        normal = t["lab"] == 0
        caps = capture_windows(segs, meta, a.runs / name)
        seeds.append(
            {
                "name": name,
                "thr": m.thr,
                "neg": t["s"][normal],
                "neg_rec": t["rec"][normal],
                "caps": caps,
            }
        )
    files = sorted(seeds[0]["caps"])
    trip = {f: f.removesuffix("_masquerade") for f in files}
    inj = [f for f in files if not f.endswith("_masquerade")]
    clusters = sorted(set(trip.values()))
    a2_files = [
        f
        for f in files
        if seeds[0]["caps"][f][2].sum() >= MIN_CLEAN and seeds[0]["caps"][f][1].any()
    ]

    def a1(sd, neg_i, caps_sel):
        clean = np.concatenate([sd["caps"][f][0][sd["caps"][f][2]] for f in caps_sel])
        return float((clean > sd["thr"]).mean() - (sd["neg"][neg_i] > sd["thr"]).mean())

    def a2_file(sd, f, neg_i):
        score, att, clean = sd["caps"][f]
        return ev.auc(sd["neg"][neg_i], score[att]) - ev.auc(score[clean], score[att])

    all_neg = np.arange(len(seeds[0]["neg"]))
    point_a1 = float(np.mean([a1(sd, all_neg, inj) for sd in seeds]))
    per_file = {f: [a2_file(sd, f, all_neg) for sd in seeds] for f in a2_files}
    point_a2 = float(np.mean([np.mean(v) for v in per_file.values()]))

    recs = sorted(set(seeds[0]["neg_rec"]))
    by_rec = {r: np.flatnonzero(seeds[0]["neg_rec"] == r) for r in recs}
    for sd in seeds[1:]:  # 3 個種子的測試正常窗口要是同一批
        assert (sd["neg_rec"] == seeds[0]["neg_rec"]).all()
    rng = np.random.default_rng(SEED)
    d1, d2 = [], []
    for _ in range(B):
        neg_i = np.concatenate([by_rec[recs[j]] for j in rng.integers(0, len(recs), len(recs))])
        cl = [clusters[j] for j in rng.integers(0, len(clusters), len(clusters))]
        sel_inj = [c for c in cl if c in inj]
        sel_a2 = [f for c in cl for f in a2_files if trip[f] == c]
        d1.append(np.mean([a1(sd, neg_i, sel_inj) for sd in seeds]))
        d2.append(np.mean([np.mean([a2_file(sd, f, neg_i) for f in sel_a2]) for sd in seeds]))
    ci1 = [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]
    ci2 = [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]

    detail = {}
    for f in files:
        rows = []
        for sd in seeds:
            score, att, clean = sd["caps"][f]
            rows.append(
                {
                    "clean_windows": int(clean.sum()),
                    "attack_windows": int(att.sum()),
                    "fpr_clean": float((score[clean] > sd["thr"]).mean()) if clean.any() else None,
                    "auc_vs_test_normal": ev.auc(sd["neg"], score[att]) if att.any() else None,
                    "auc_vs_own_clean": ev.auc(score[clean], score[att])
                    if att.any() and clean.any()
                    else None,
                }
            )
        detail[f] = {"in_a1": f in inj, "in_a2": f in a2_files, "seeds": rows}
    per_seed = [
        {
            "name": sd["name"],
            "threshold": sd["thr"],
            "fpr_test_normal": float((sd["neg"] > sd["thr"]).mean()),
            "fpr_clean": float(
                (
                    np.concatenate([sd["caps"][f][0][sd["caps"][f][2]] for f in inj]) > sd["thr"]
                ).mean()
            ),
            "clean_windows": int(sum(sd["caps"][f][2].sum() for f in inj)),
            "auc_seen_mean": float(
                np.mean([ev.auc(sd["neg"], sd["caps"][f][0][sd["caps"][f][1]]) for f in a2_files])
            ),
            "auc_unseen_mean": float(
                np.mean(
                    [
                        ev.auc(
                            sd["caps"][f][0][sd["caps"][f][2]], sd["caps"][f][0][sd["caps"][f][1]]
                        )
                        for f in a2_files
                    ]
                )
            ),
        }
        for sd in seeds
    ]
    res = {
        "preregistration": "docs/steps/2.2-18-recording-holdout.md",
        "margin_s": MARGIN_S,
        "min_clean": MIN_CLEAN,
        "bootstrap": {"draws": B, "seed": SEED},
        "a1": {
            "diff": point_a1,
            "ci95": ci1,
            "limit": LIMIT["a1"],
            "verdict": verdict(point_a1, ci1[1], LIMIT["a1"]),
            "captures": inj,
        },
        "a2": {
            "diff": point_a2,
            "ci95": ci2,
            "limit": LIMIT["a2"],
            "verdict": verdict(point_a2, ci2[1], LIMIT["a2"]),
            "files": a2_files,
            "excluded": [f for f in files if f not in a2_files],
        },
        "per_seed": per_seed,
        "per_file": detail,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "a.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"A1 誤報率差 {point_a1 * 100:+.2f} 個百分點 [{ci1[0] * 100:+.2f}, {ci1[1] * 100:+.2f}]"
        f" → {res['a1']['verdict']}"
    )
    print(f"A2 AUROC 差 {point_a2:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}] → {res['a2']['verdict']}")
    for r in per_seed:
        print(
            f"  {r['name']}: 誤報 測試正常 {r['fpr_test_normal'] * 100:.2f}% 乾淨 "
            f"{r['fpr_clean'] * 100:.2f}%（{r['clean_windows']} 窗）；AUROC 看過 "
            f"{r['auc_seen_mean']:.4f} 沒看過 {r['auc_unseen_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
