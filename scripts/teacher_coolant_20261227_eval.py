"""2.2-25 分析：5 種打分方式 × 6 個老師，照事前登記的規則判定（筆電，只用 numpy）。

事前登記：docs/steps/2.2-25-teacher-coolant-scoring.md（結果出來前寫好）。
輸入：teacher_coolant_20261227.py 在主機二存的 <老師>/scores-msg.npz、scores-bytes.npz。

  PYTHONPATH=src uvx --python 3.11 --with numpy python scripts/teacher_coolant_20261227_eval.py \
      C:/Users/asd45/data/can-fl/teacher-road/coolant-20261227 results/teacher-coolant-20261227

只讀開發集、校準集、人工攻擊；沒有測試集。
"""

import argparse
import json
from pathlib import Path

import numpy as np

from canfl.teacher import road, screen

TEACHERS = {
    3: [
        "scr-data-ep3-s0-20261127",
        "scr-data-ep3-s1-confirm-20261129",
        "scr-data-ep3-s2-confirm-20261129",
    ],
    5: ["ep5-s0-20261222", "ep5-s1-20261222", "ep5-s2-20261222"],
}
VARIANTS = ("F0", "N", "V", "VN", "NV")  # 差不多時取簡單的：照這個順序
SYN = ("synlow", "synhigh", "synins", "coolmasq", "coolins")
CAL_SEED, MIN_COUNT, SIGMA_FLOOR, K = 2312, 50, 0.1, 5
GUARD = ("accelerator", "masq_correlated_signal")  # 2.2-20 F2 變差的兩類
REF_2313 = {"coolmasq": 0.4897, "coolins": 0.6252}  # 2.3-13 定案老師種子 0 的 AUROC


def halves(n):
    """校準集分 A、B 兩半（跟學生的 fm_train.calibration_halves 同一個種子和做法）。"""
    order = np.random.default_rng(CAL_SEED).permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2 :])


def id_tables(nll, ids):
    """校準集 A 半每個 ID 的平均、標準差（下限 0.1）；不到 50 條的 ID 和沒看過的 ID 用整體的。"""
    v = np.isfinite(nll)
    x, i = nll[v].astype(np.float64), ids[v]
    g_mu, g_sd = float(x.mean()), max(float(x.std()), SIGMA_FLOOR)
    mu = np.full(4096, g_mu)
    sd = np.full(4096, g_sd)
    n_id = 0
    for u in np.unique(i):
        m = i == u
        if m.sum() >= MIN_COUNT:
            mu[u], sd[u] = x[m].mean(), max(x[m].std(), SIGMA_FLOOR)
            n_id += 1
    return mu, sd, {"global_mu": g_mu, "global_sd": g_sd, "ids_with_own_stats": n_id}


def window(m):
    return screen.window_scores(m, k=K)


def top5_hit(m, pos):
    top = np.argsort(-np.nan_to_num(m, nan=-np.inf), axis=1)[:, :K]
    hits = [bool(set(p[p >= 0].tolist()) & set(t.tolist())) for p, t in zip(pos, top, strict=True)]
    return float(np.mean(hits))


def load_teacher(root: Path, name: str):
    z = {m: np.load(root / name / f"scores-{m}.npz") for m in ("msg", "bytes")}
    meta = {m: json.loads((root / name / f"scores-{m}.json").read_text("utf-8")) for m in z}
    for key in ("dev", "cal", *SYN):
        for f in ("idx", "canid", "label"):
            if not np.array_equal(z["msg"][f"{key}_{f}"], z["bytes"][f"{key}_{f}"]):
                raise SystemExit(f"{name} {key}_{f}：兩種遮法的窗口不一樣")
    return z, meta


def evaluate(z):
    """回傳一個老師的 5 種打分方式的指標。"""
    msg, byt = z["msg"], z["bytes"]
    a_half, b_half = halves(len(msg["cal_idx"]))
    ids = {k: msg[f"{k}_canid"] for k in ("dev", "cal", *SYN)}
    tabs, info = {}, {}
    for mode, src in (("N", msg), ("VN", byt)):
        mu, sd, info[mode] = id_tables(src["cal_nll"][a_half], ids["cal"][a_half])
        tabs[mode] = (mu, sd)

    def msg_scores(v, key):
        if v == "F0":
            return msg[f"{key}_nll"].astype(np.float64)
        if v == "V":
            return byt[f"{key}_nll"].astype(np.float64)
        src = msg if v == "N" else byt
        mu, sd = tabs[v]
        return (src[f"{key}_nll"] - mu[ids[key]]) / sd[ids[key]]

    keys = ("dev", "cal", *SYN)
    ms = {v: {k: msg_scores(v, k) for k in keys} for v in ("F0", "N", "V", "VN")}
    ws = {v: {k: window(ms[v][k]) for k in keys} for v in ms}
    align = {}
    for v in ("N", "VN"):
        q50, q99 = np.quantile(ws[v]["cal"][a_half], [0.5, 0.99])
        align[v] = (float(q50), float(q99))
    ws["NV"] = {
        k: np.maximum(
            *[(ws[v][k] - align[v][0]) / (align[v][1] - align[v][0]) for v in ("N", "VN")]
        )
        for k in keys
    }
    labels = msg["dev_label"]
    normal = labels == 0
    if normal[:1000].sum() != 1000 or normal[1000:].any():
        raise SystemExit("開發集前 1,000 窗應該是正常窗、後面都是攻擊窗")
    out = {}
    for v in VARIANTS:
        w = ws[v]
        if np.isnan(w["cal"]).any() or np.isnan(w["dev"]).any():
            raise SystemExit(f"{v}：有窗口沒有分數")
        thr = float(np.quantile(w["cal"][b_half], 0.99))
        neg = w["dev"][normal]
        per = {}
        for lab in np.unique(labels[~normal]):
            pos = w["dev"][labels == lab]
            per[road.ATTACKS[int(lab)]] = {
                "n": int(len(pos)),
                "auroc": screen._auc(neg, pos),
                "detection": float((pos > thr).mean()),
            }
        row = {
            "threshold": thr,
            "dev_macro": float(np.mean([p["auroc"] for p in per.values()])),
            "dev_detection": float((w["dev"][~normal] > thr).mean()),
            "dev_fpr": float((neg > thr).mean()),
            "per_class": per,
        }
        for k in SYN:
            pos = w[k]
            base = msg[f"{k}_base"]
            if not np.array_equal(msg["dev_idx"][base], msg[f"{k}_idx"]):
                raise SystemExit(f"{k}：基底窗口對不上開發集正常窗")
            row[k] = {
                "n": int(len(pos)),
                "auroc": screen._auc(neg, pos),
                "detection": float((pos > thr).mean()),
                "paired_rise": float(np.mean(pos - neg[base])),
                "top5_hit": None if v == "NV" else top5_hit(ms[v][k], msg[f"{k}_pos"]),
            }
        row["cool"] = (row["coolmasq"]["auroc"] + row["coolins"]["auroc"]) / 2
        out[v] = row
    out["_info"] = {"id_stats": info, "align": align, "cal_halves": [len(a_half), len(b_half)]}
    return out


def mean(xs):
    return float(np.mean(xs))


def judge(res, ep):
    """登記的判定：每個變體跟同一個老師的 F0 比（3 個種子配對）。"""
    seeds = res[ep]
    out = {}
    for v in VARIANTS[1:]:
        d = {
            "dev_macro": [s[v]["dev_macro"] - s["F0"]["dev_macro"] for s in seeds],
            "cool": [s[v]["cool"] - s["F0"]["cool"] for s in seeds],
            "synlow_det": [
                s[v]["synlow"]["detection"] - s["F0"]["synlow"]["detection"] for s in seeds
            ],
            "synhigh_det": [
                s[v]["synhigh"]["detection"] - s["F0"]["synhigh"]["detection"] for s in seeds
            ],
        }
        for c in GUARD:
            d[c] = [s[v]["per_class"][c]["auroc"] - s["F0"]["per_class"][c]["auroc"] for s in seeds]
        fpr = mean([s[v]["dev_fpr"] for s in seeds])
        gates = {
            "dev_macro": mean(d["dev_macro"]) >= -0.005,
            "dev_fpr": fpr <= 0.02,
            "synlow_det": mean(d["synlow_det"]) >= -0.05,
            "synhigh_det": mean(d["synhigh_det"]) >= -0.05,
            **{c: mean(d[c]) >= -0.01 for c in GUARD},
        }
        effect = mean(d["cool"]) >= 0.05 and all(x > 0 for x in d["cool"])
        out[v] = {
            "delta_mean": {k: mean(x) for k, x in d.items()},
            "delta_seeds": d,
            "dev_fpr_mean": fpr,
            "gates": gates,
            "effect": effect,
            "effective": all(gates.values()) and effect,
            "cool_mean": mean([s[v]["cool"] for s in seeds]),
        }
    ok = [v for v in VARIANTS[1:] if out[v]["effective"]]
    if ok:
        best = max(out[v]["cool_mean"] for v in ok)
        chosen = next(v for v in VARIANTS[1:] if v in ok and out[v]["cool_mean"] >= best - 0.01)
    else:
        chosen = "F0"
    return {"variants": out, "chosen": chosen}


def summary_rows(res, ep):
    rows = {}
    for v in VARIANTS:
        s = [r[v] for r in res[ep]]
        rows[v] = {
            "dev_macro": mean([x["dev_macro"] for x in s]),
            "dev_detection": mean([x["dev_detection"] for x in s]),
            "dev_fpr": mean([x["dev_fpr"] for x in s]),
            **{c: mean([x["per_class"][c]["auroc"] for x in s]) for c in GUARD},
            **{f"{k}_auroc": mean([x[k]["auroc"] for x in s]) for k in SYN},
            **{f"{k}_det": mean([x[k]["detection"] for x in s]) for k in SYN},
            **{
                f"{k}_top5": (None if v == "NV" else mean([x[k]["top5_hit"] for x in s]))
                for k in SYN
            },
            "cool": mean([x["cool"] for x in s]),
        }
    return rows


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def report(res, judged, checks, epochs_diff):
    lines = [
        "# 2.2-25 冷卻液：打分方式與 5 輪老師（開發集）",
        "",
        "自動產生：`scripts/teacher_coolant_20261227_eval.py`。事前登記與判定規則見 "
        "[docs/steps/2.2-25-teacher-coolant-scoring.md](../../docs/steps/2.2-25-teacher-coolant-scoring.md)。"
        "全部只用開發集、校準集和人工攻擊，**沒有用測試集**。數字是 3 個種子的平均；"
        "門檻＝各打分方式在校準集 B 半的 q99。",
        "",
    ]
    for ep in (3, 5):
        rows = summary_rows(res, ep)
        lines += [
            f"## {ep} 輪老師",
            "",
            "| 打分 | 開發 10 類 | 開發偵測率 | 開發誤報 | `accelerator` "
            "| `masq_correlated_signal` "
            "| 仿冷卻液偽裝 AUROC／偵測率 | 仿冷卻液注入 AUROC／偵測率 | 冷卻液平均 AUROC "
            "| `synlow` 偵測率 | `synhigh` 偵測率 | `synins` AUROC／偵測率 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for v in VARIANTS:
            r = rows[v]
            lines.append(
                f"| {v} | {f3(r['dev_macro'])} | {pct(r['dev_detection'])} | {pct(r['dev_fpr'])} "
                f"| {f3(r['accelerator'])} | {f3(r['masq_correlated_signal'])} "
                f"| {f3(r['coolmasq_auroc'])}／{pct(r['coolmasq_det'])} "
                f"| {f3(r['coolins_auroc'])}／{pct(r['coolins_det'])} | **{f3(r['cool'])}** "
                f"| {pct(r['synlow_det'])} | {pct(r['synhigh_det'])} "
                f"| {f3(r['synins_auroc'])}／{pct(r['synins_det'])} |"
            )
        lines += [
            "",
            "被改的報文排進最高 5 條的比例（仿冷卻液偽裝／注入）："
            + "；".join(
                f"{v} {pct(rows[v]['coolmasq_top5'])}／{pct(rows[v]['coolins_top5'])}"
                for v in VARIANTS
                if v != "NV"
            )
            + "。",
            "",
            "判定（跟同一個老師的 F0 比，3 個種子配對）：",
            "",
            "| 打分 | 冷卻液 AUROC 差（種子 0／1／2） | 開發 10 類差 | 開發誤報 "
            "| `synlow`／`synhigh` 偵測率差 "
            "| `accelerator`／`masq_correlated_signal` 差 | 門檻條件 | 效果 | 有效 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for v in VARIANTS[1:]:
            j = judged[ep]["variants"][v]
            dm, ds = j["delta_mean"], j["delta_seeds"]
            failed = [k for k, ok in j["gates"].items() if not ok]
            lines.append(
                f"| {v} | {dm['cool']:+.3f}（{'／'.join(f'{x:+.3f}' for x in ds['cool'])}） "
                f"| {dm['dev_macro']:+.4f} | {pct(j['dev_fpr_mean'])} "
                f"| {100 * dm['synlow_det']:+.1f}／{100 * dm['synhigh_det']:+.1f} 點 "
                f"| {dm['accelerator']:+.3f}／{dm['masq_correlated_signal']:+.3f} "
                f"| {'過' if not failed else '沒過：' + '、'.join(failed)} "
                f"| {'是' if j['effect'] else '否'} | {'**是**' if j['effective'] else '否'} |"
            )
        lines += ["", f"**{ep} 輪老師選定：{judged[ep]['chosen']}**", ""]
    lines += [
        "## 5 輪 − 3 輪（同種子配對，只報）",
        "",
        "| 打分 | 開發 10 類 | 開發偵測率 | 開發誤報 | 冷卻液平均 AUROC | `synins` AUROC |",
        "|---|---|---|---|---|---|",
    ]
    for v, d in epochs_diff.items():
        lines.append(
            f"| {v} | {d['dev_macro']:+.4f} | {100 * d['dev_detection']:+.1f} 點 "
            f"| {100 * d['dev_fpr']:+.2f} 點 | {d['cool']:+.3f} | {d['synins_auroc']:+.3f} |"
        )
    lines += ["", "## 核對", ""]
    lines += [f"- {k}：{v}" for k, v in checks.items()]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    res, metas = {}, {}
    for ep, names in TEACHERS.items():
        res[ep] = []
        for n in names:
            z, metas[n] = load_teacher(a.root, n)
            res[ep].append(evaluate(z))
    judged = {ep: judge(res, ep) for ep in TEACHERS}
    checks = {}
    s0 = res[3][0]["F0"]
    for k, ref in REF_2313.items():
        d = s0[k]["auroc"] - ref
        checks[f"F0 種子 0 {k} AUROC 跟 2.3-13 差"] = (
            f"{d:+.4f}（{'一致' if abs(d) <= 0.002 else '不一致'}）"
        )
    for n, m in metas.items():
        c = m["msg"].get("check_dev_vs_msgscores_dev_maxdiff")
        if c is not None:
            checks[f"{n} 開發集 F0 跟舊 msgscores-dev 最大差"] = c
        checks[f"{n} 窗數"] = m["msg"]["sets"]
    epochs_diff = {}
    for v in VARIANTS:
        d = {}
        for key in ("dev_macro", "dev_detection", "dev_fpr", "cool"):
            d[key] = mean([res[5][i][v][key] - res[3][i][v][key] for i in range(3)])
        d["synins_auroc"] = mean(
            [res[5][i][v]["synins"]["auroc"] - res[3][i][v]["synins"]["auroc"] for i in range(3)]
        )
        epochs_diff[v] = d
    a.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "teachers": TEACHERS,
        "per_teacher": {
            str(ep): {n: r for n, r in zip(TEACHERS[ep], res[ep], strict=True)} for ep in TEACHERS
        },
        "judged": {str(ep): j for ep, j in judged.items()},
        "epochs_diff": epochs_diff,
        "checks": checks,
        "meta": metas,
        "constants": {
            "cal_seed": CAL_SEED,
            "min_count": MIN_COUNT,
            "sigma_floor": SIGMA_FLOOR,
            "k": K,
        },
    }
    (a.out / "coolant.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (a.out / "README.md").write_text(report(res, judged, checks, epochs_diff), encoding="utf-8")
    print(json.dumps({str(ep): j["chosen"] for ep, j in judged.items()}, ensure_ascii=False))
    print(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
