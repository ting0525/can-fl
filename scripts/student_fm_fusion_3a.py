"""2.3-15 (3a): dev-only comparison of Student dual-head fusion rules (no retraining).

Compares 22 fusion rules (bounded empirical percentile, uncapped z-score, and uncapped linear
quantile alignment) for main-M (seeds 0-2) strictly on development data:
  1. Percentile saturation audit (ph == 1.0 counts) on the 4 dev Moriano masquerade captures.
  2. Dev 10-class macro AUROC, accelerator AUROC, q99 recall/FPR, and dev 4-capture Moriano AUC.
  3. Dev leave-one-family-out (LOO, 6 unseen families x 3 seeds) AUROC and q99 recall.

Test recordings and the 3,090-window test set are never loaded or scored.

Example:
    PYTHONPATH=src:scripts python scripts/student_fm_fusion_3a.py \
        --out ~/data/can-fl/demo-runs/fusion-3a-20261218/full-2.3-15.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import teacher_road_lit_eval as lit
import torch
from sklearn.metrics import roc_auc_score

from canfl.student import data, fm_holdout, fm_train
from canfl.student.model import Windows
from canfl.teacher import capture, road, screen

DEV_RECS = (
    "correlated_signal_attack_1_masquerade",
    "max_speedometer_attack_1_masquerade",
    "reverse_light_off_attack_2_masquerade",
    "reverse_light_on_attack_2_masquerade",
)
GRID = [(w, dl) for w in range(50, 401, 50) for dl in range(10, w + 1, 10)]
SEEDS = (0, 1, 2)
ALL_RULES = (
    "pct_max",
    "pct_w05",
    "pct_w10",
    "pct_w15",
    "pct_w20",
    "pct_w25",
    "pct_w30",
    "pct_w40",
    "pct_mean",
    "pct_w70",
    "pct_w80",
    "pct_w90",
    "pct_geom",
    "pct_min",
    "fill_only",
    "head_only",
    "z_max",
    "z_mean",
    "z_head",
    "z_fill",
    "q_align_max",
    "q_align_mean",
)
LOO_RULES = ("pct_max", "z_max", "z_mean", "q_align_max", "q_align_mean")


def per_message(n, starts, scores):
    out = np.full(n, np.nan)
    for st, val in zip(starts[::-1], scores[::-1], strict=True):
        out[st : st + data.WINDOW] = val
    return out


def moriano_mean_auc(t, x, a, b):
    total_t = t[-1]
    rmax = lit.RangeMax(x)
    aucs = np.full(len(GRID), np.nan)
    for g, (w, dl) in enumerate(GRID):
        ws, we, lab = lit.moriano_windows(total_t, a, b, w, dl)
        lo = np.searchsorted(t, ws, "left")
        hi = np.searchsorted(t, we, "right")
        s = lit.range_reduce(x, lo, hi, "max", rmax)
        ok = ~np.isnan(s)
        if lab[ok].min() != lab[ok].max():
            aucs[g] = roc_auc_score(lab[ok], s[ok])
    return float(np.nanmean(aucs))


def make_rule_scores(ca, fill, head):
    pf = fm_train.percentiles(ca["fill"], fill)
    ph = fm_train.percentiles(ca["head"], head)
    zf = (fill - ca["fill"].mean()) / ca["fill"].std()
    zh = (head - ca["head"].mean()) / ca["head"].std()
    rf = fm_train.quantile_align(ca["fill"], fill)
    rh = fm_train.quantile_align(ca["head"], head)
    out = {
        "pct_max": np.maximum(pf, ph),
        "pct_mean": 0.5 * pf + 0.5 * ph,
        "pct_geom": np.sqrt(pf * ph),
        "pct_min": np.minimum(pf, ph),
        "fill_only": pf,
        "head_only": ph,
        "z_max": np.maximum(zf, zh),
        "z_mean": 0.5 * zf + 0.5 * zh,
        "z_head": zh,
        "z_fill": zf,
        "q_align_max": np.maximum(rf, rh),
        "q_align_mean": 0.5 * rf + 0.5 * rh,
    }
    for w_int in (5, 10, 15, 20, 25, 30, 40, 70, 80, 90):
        w = w_int / 100.0
        out[f"pct_w{w_int:02d}"] = w * pf + (1.0 - w) * ph
    return out


def score_cal_halves(run_dir, vocab, cal, ha, hb, device):
    model, _, head = fm_holdout.load_model(run_dir, vocab, device)
    with torch.no_grad():
        ca = fm_train.score_windows(model, Windows(*(x[ha] for x in cal)), device, head)
        cb = fm_train.score_windows(model, Windows(*(x[hb] for x in cal)), device, head)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ca, cb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--home", type=Path, default=Path.home() / "data" / "can-fl", help="can-fl data root"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    home = args.home
    study = home / "student-road/runs/student-fm-guided-20261129"
    cal_path = home / "student-road/runs/road-student-d25-20261129/shared/calibration.npz"
    shared_path = (
        home / "student-road/runs/road-student-followup-20261129/exp3/shared/manifest.json"
    )
    dry_dir = home / "demo-runs/fm-test-dryrun-20261218/result/scores"
    tiles = np.load(home / "demo-runs/moriano-student-20261218/result-tiles.npz")
    meta = json.loads((home / "raw/road/road/attacks/capture_metadata.json").read_text())

    context = data.RoadWindows.load()
    rec_info = {}
    for rec in DEV_RECS:
        segs = [i for i, s in enumerate(context.segments) if s.name.split("#")[0] == rec]
        seg = context.segments[segs[0]]
        rows = context.table[context.recordings == rec]
        if not np.all(rows["part"] == "val"):
            raise ValueError(f"Refusing non-development recording: {rec}")
        starts = capture.tile(len(seg.frames), data.WINDOW)
        t = seg.frames.ts - seg.frames.ts[0]
        a, b = meta[rec]["injection_interval"]
        rec_info[rec] = (t, starts, a, b)

    vocab = np.asarray(json.loads(shared_path.read_text())["id_vocab"])
    cal = fm_train.load_windows(cal_path, vocab, ("label", "recording_group"))[0]
    ha, hb = fm_train.calibration_halves(len(cal.ids))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. C1b dev 1760 + 4 dev Moriano + seed-0 saturation audit
    c1b_rows = {r: [] for r in ALL_RULES}
    saturation_s0 = {}
    for s in SEEDS:
        ca, cb = score_cal_halves(study / "C1b" / f"main-M-s{s}", vocab, cal, ha, hb, device)
        dz = np.load(dry_dir / f"C1b__main-M-s{s}.npz")
        dev_labels = dz["labels"]
        dev_s = make_rule_scores(ca, dz["fill"], dz["head"])
        b_s = make_rule_scores(ca, cb["fill"], cb["head"])
        tile_s = {}
        for rec in DEV_RECS:
            tf = tiles[f"main-M-s{s}|{rec}|fill"]
            th = tiles[f"main-M-s{s}|{rec}|head"]
            tile_s[rec] = make_rule_scores(ca, tf, th)
            if s == 0:
                a, b = meta[rec]["injection_interval"]
                tt0, tt1 = tiles[f"{rec}|tile_t0"], tiles[f"{rec}|tile_t1"]
                out_m, in_m = (tt1 < a) | (tt0 > b), (tt0 >= a) & (tt1 <= b)
                ph = fm_train.percentiles(ca["head"], th)
                saturation_s0[rec] = {
                    "outside_ph_eq_1": int((ph[out_m] == 1.0).sum()),
                    "inside_ph_eq_1": int((ph[in_m] == 1.0).sum()),
                    "outside_raw_head_max": float(th[out_m].max()),
                    "inside_raw_head_median": float(np.median(th[in_m])),
                }
        for rname in ALL_RULES:
            fd = dev_s[rname]
            q99 = float(np.quantile(b_s[rname], 0.99))
            auc_m = fm_train.auc_metrics(fd, dev_labels)
            alarms = fd > q99
            m_aucs = [
                moriano_mean_auc(
                    rec_info[rec][0],
                    per_message(len(rec_info[rec][0]), rec_info[rec][1], tile_s[rec][rname]),
                    rec_info[rec][2],
                    rec_info[rec][3],
                )
                for rec in DEV_RECS
            ]
            c1b_rows[rname].append(
                {
                    "seed": s,
                    "macro10": float(auc_m["macro_auc"]),
                    "accel": float(auc_m["per_class"]["accelerator"]),
                    "recall": float(alarms[dev_labels > 0].mean()),
                    "fpr": float(alarms[dev_labels == 0].mean()),
                    "moriano4": float(np.mean(m_aucs)),
                }
            )

    c1b_summary = {}
    for rname, rows in c1b_rows.items():
        c1b_summary[rname] = {
            k: float(np.mean([row[k] for row in rows]))
            for k in ("macro10", "accel", "recall", "fpr", "moriano4")
        }
        c1b_summary[rname]["per_seed"] = rows

    # 2. Dev LOO (6 unseen families x 3 seeds)
    loo_aucs = {r: {f: [] for f in data.FAMILIES} for r in LOO_RULES}
    loo_recs = {r: {f: [] for f in data.FAMILIES} for r in LOO_RULES}
    for fam in data.FAMILIES:
        held = [k for k, n in road.ATTACKS.items() if n.removeprefix("masq_") == fam]
        for s in SEEDS:
            run_dir = study / "C2-loo" / f"{fam}-main-M-s{s}"
            ca, cb = score_cal_halves(run_dir, vocab, cal, ha, hb, device)
            dz = np.load(dry_dir / f"C2-loo__{fam}-main-M-s{s}.npz")
            labels = dz["labels"]
            normal = labels == 0
            ds = make_rule_scores(ca, dz["fill"], dz["head"])
            bs = make_rule_scores(ca, cb["fill"], cb["head"])
            for rname in LOO_RULES:
                q99 = float(np.quantile(bs[rname], 0.99))
                fd = ds[rname]
                aucs = [
                    screen._auc(fd[normal], fd[labels == k]) for k in held if (labels == k).any()
                ]
                tprs = [float((fd[labels == k] > q99).mean()) for k in held if (labels == k).any()]
                loo_aucs[rname][fam].append(float(np.mean(aucs)))
                loo_recs[rname][fam].append(float(np.mean(tprs)))

    loo_summary = {}
    for rname in LOO_RULES:
        per_fam = {
            f: {
                "auc": float(np.mean(loo_aucs[rname][f])),
                "recall": float(np.mean(loo_recs[rname][f])),
            }
            for f in data.FAMILIES
        }
        loo_summary[rname] = {
            "mean_auc": float(np.mean([v["auc"] for v in per_fam.values()])),
            "mean_recall": float(np.mean([v["recall"] for v in per_fam.values()])),
            "per_family": per_fam,
        }

    payload = {
        "seconds": time.monotonic() - t0,
        "saturation_s0": saturation_s0,
        "c1b_dev": c1b_summary,
        "loo_dev_3seed": loo_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} in {payload['seconds']:.1f}s")


if __name__ == "__main__":
    main()
