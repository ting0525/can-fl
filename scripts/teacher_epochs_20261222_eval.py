"""2.2-23：老師練 5 輪對 3 輪（事前登記：docs/steps/2.2-23-teacher-epochs.md）。

只讀開發集、校準集的逐報文分數和 train.json，在筆電用 CPU 算；不讀測試集、不讀整段打分。
- 核對（--check 只做這一步）：3 輪（定案老師）的開發集 10 類 AUROC 跟 2.2-17 的紀錄
  （results/teacher-rerun-20261203/windows.json）逐位相同；1.5 輪跟 results/teacher-road-screen/
  seeds.json 相同；所有老師的開發窗、校準窗是同一批。
- 5 輪的設定核對：跟定案老師的 config.json 比，只有名稱、種子、輪數、時間上限、commit 可以不同，
  卡要是 RTX 4060 Ti（D39）。
- 判定（只看開發集 10 類平均 AUROC）：5 輪 − 3 輪，同種子配對，95% 區間（3 對，t = 4.303）。
- 只報：逐類 AUROC、校準 q99 的偵測率和誤報率、驗證損失曲線（最低點、回升）、訓練損失和差距、
  訓練時間、顯存峰值。
- 圖：輪數 vs 開發集 10 類 AUROC（1.5、3、5 輪）；3 輪、5 輪的驗證損失曲線。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn --with matplotlib \\
        python scripts/teacher_epochs_20261222_eval.py <runs> <輸出資料夾> [--check]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from canfl.teacher import screen

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")

EPOCHS = {
    "1.5": ["scr-data-s0", "scr-data-s1", "scr-data-s2"],
    "3": ev.GROUPS["current"],
    "5": [f"ep5-s{s}-20261222" for s in range(3)],
}
EP = {"1.5": 1.5, "3": 3.0, "5": 5.0}
T975 = 4.303  # t 分布 95%，自由度 2（3 對）
EVAL_EVERY = 100
REC_EP3 = REPO / "results" / "teacher-rerun-20261203" / "windows.json"
REC_EP15 = REPO / "results" / "teacher-road-screen" / "seeds.json"
FREE = {"name", "seed", "epochs", "max_minutes", "commit", "host"}  # 5 輪可以跟定案不同的欄位
GPU = "NVIDIA GeForce RTX 4060 Ti"
COLOR = {"1.5": "#666666", "3": "#257de0", "5": "#f47230"}  # 預設色票第 1、2 格（藍、橘）
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
NOTE = "只看開發集和校準集；5 輪老師不取代定案老師（規則 0）"


def stats(xs):
    a = np.asarray(xs, float)
    return {"values": a.tolist(), "mean": float(a.mean()), "sd": float(a.std(ddof=1))}


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = float(d.mean())
    h = T975 * float(d.std(ddof=1)) / np.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "ci95": [m - h, m + h]}


def verdict(p):
    lo, hi = p["ci95"]
    if lo > 0:
        return "練更久還在進步"
    if hi < 0:
        return "3 輪較好"
    return "看不出差別：3 輪已經夠"


class Run:
    """一個老師的開發集、校準集分數、config 和 train.json（不讀測試集）。"""

    def __init__(self, runs: Path, name: str):
        d = runs / name
        self.name = name
        cal = ev.load_set(d, "cal")
        self.cal_idx = cal[1]
        self.thr = float(np.percentile(screen.window_scores(cal[0]), 99))
        nll, idx, lab, rec = ev.load_set(d, "dev")
        self.sets = {"dev": {"s": screen.window_scores(nll), "idx": idx, "lab": lab, "rec": rec}}
        self.cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.train = json.loads((d / "train.json").read_text(encoding="utf-8"))

    def dev(self):
        normal, _, by_cls = ev.split_index(self, "dev")
        m = ev.metrics(self.sets["dev"]["s"], self.thr, normal, by_cls, detail=True)
        m["n_normal"], m["n_attack"] = len(normal), int(sum(len(v) for v in by_cls.values()))
        m["threshold_cal_q99"], m["n_cal"] = self.thr, len(self.cal_idx)
        return m


def curve(t: dict, epochs: float) -> dict:
    step = np.asarray(t["step"])
    val = np.asarray(t["val"], float)
    per_epoch = t["total_updates"] / epochs
    i = int(np.argmin(val))
    full = [k for k in range(1, len(step)) if step[k] % EVAL_EVERY == 0]  # 完整的 100 步區間
    j = full[-1]
    gaps = [val[k] - t["train"][k] for k in full[-5:]]
    by_epoch = {}
    for e in range(1, int(np.ceil(epochs)) + 1):
        k = int(np.searchsorted(step, min(e * per_epoch, step[-1]), "right")) - 1
        by_epoch[str(e)] = {"step": int(step[k]), "val": float(val[k])}
    return {
        "total_updates": int(t["total_updates"]),
        "updates": int(t["updates"]),
        "per_epoch": per_epoch,
        "start_val": float(val[0]),
        "min_val": float(val[i]),
        "min_step": int(step[i]),
        "min_epoch": float(step[i] / per_epoch),
        "min_is_last": i == len(val) - 1,
        "steps_after_min": int(step[-1] - step[i]),
        "last_step": int(step[-1]),
        "last_val": float(val[-1]),
        "rise_last_minus_min": float(val[-1] - val[i]),
        "val_by_epoch": by_epoch,
        "train_last_full": float(t["train"][j]),
        "val_last_full": float(val[j]),
        "gap_last_full": float(val[j] - t["train"][j]),
        "gap_step": int(step[j]),
        "gap_last5_mean": float(np.mean(gaps)),
        "best_val_saved": float(t["best_val"]),
        "minutes": float(t["minutes"][-1]),
        "peak_gpu_gib": t.get("peak_gpu_gib"),
        "stopped_by_time": bool(t["stopped_by_time"]),
    }


def checks(runs_by_ep: dict, out: dict) -> bool:
    rec3 = json.loads(REC_EP3.read_text(encoding="utf-8"))["windows"]["dev"]["models"]
    rec15 = json.loads(REC_EP15.read_text(encoding="utf-8"))["models"]
    rows, ok = {}, True
    for ep, ref in (("3", rec3), ("1.5", rec15)):
        key = "macro_auc" if ep == "3" else "dev_macro_auc"
        for r in runs_by_ep[ep]:
            got = r.dev()["macro_auc"]
            want = ref[r.name][key]
            good = abs(got - want) < 1e-12
            ok &= good
            rows[r.name] = {"dev_macro_auc": got, "record": want, "abs_diff": abs(got - want)}
            rows[r.name]["ok"] = good
            if ep == "1.5":
                d = abs(r.thr - ref[r.name]["threshold_cal_q99"])
                rows[r.name]["threshold_abs_diff"] = d
                ok &= d < 1e-9
    base = runs_by_ep["3"][0]
    same = {}
    for runs in runs_by_ep.values():
        for r in runs:
            s = bool((r.sets["dev"]["idx"] == base.sets["dev"]["idx"]).all())
            c = bool(len(r.cal_idx) == len(base.cal_idx) and (r.cal_idx == base.cal_idx).all())
            same[r.name] = {"dev_same": s, "cal_same": c}
            ok &= s and c
    out.update(records=rows, same_windows=same, ok=bool(ok))
    return ok


def config_check(runs5, final_cfg) -> dict:
    res = {}
    for s, r in enumerate(runs5):
        c = r.cfg
        diff = sorted(
            k for k in set(c) | set(final_cfg) if k not in FREE and c.get(k) != final_cfg.get(k)
        )
        want = {"seed": s, "epochs": 5.0, "max_minutes": 420.0, "gpu": GPU}
        bad = {k: c.get(k) for k, v in want.items() if c.get(k) != v}
        res[r.name] = {"differs_from_final": diff, "unexpected": bad, "commit": c.get("commit")}
        res[r.name]["ok"] = not diff and not bad
    return res


def summarize(runs_by_ep: dict) -> dict:
    out = {}
    for ep, runs in runs_by_ep.items():
        dev = [r.dev() for r in runs]
        cur = [curve(r.train, EP[ep]) for r in runs]
        classes = list(dev[0]["per_class"])
        out[ep] = {
            "runs": [r.name for r in runs],
            "dev_macro_auc": stats([d["macro_auc"] for d in dev]),
            "dev_pooled_auc": stats([d["pooled_auc"] for d in dev]),
            "dev_tpr": stats([d["tpr"] for d in dev]),
            "dev_fpr": stats([d["fpr"] for d in dev]),
            "threshold_cal_q99": stats([d["threshold_cal_q99"] for d in dev]),
            "per_class_auc": {c: stats([d["per_class"][c]["auc"] for d in dev]) for c in classes},
            "per_class_tpr": {c: stats([d["per_class"][c]["tpr"] for d in dev]) for c in classes},
            "minutes": stats([c["minutes"] for c in cur]),
            "per_seed_dev": dev,
            "per_seed_curve": cur,
            "n": {
                "normal": dev[0]["n_normal"],
                "attack": dev[0]["n_attack"],
                "cal": dev[0]["n_cal"],
            },
        }
    return out


def compare(summ: dict, a: str, b: str) -> dict:
    A, B = summ[a]["per_seed_dev"], summ[b]["per_seed_dev"]
    p = {k: paired([x[k] for x in A], [x[k] for x in B]) for k in ("macro_auc", "tpr", "fpr")}
    p["per_class_auc"] = {
        c: paired([x["per_class"][c]["auc"] for x in A], [x["per_class"][c]["auc"] for x in B])
        for c in A[0]["per_class"]
    }
    return p


# ---------- 圖 ----------


def _style(plt):
    plt.rcParams.update(
        {
            "font.family": ["Microsoft JhengHei", "sans-serif"],
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )


def plot_auc(summ: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    eps = [e for e in ("1.5", "3", "5") if e in summ]
    xs = [EP[e] for e in eps]
    means = [summ[e]["dev_macro_auc"]["mean"] for e in eps]
    ax.plot(xs, means, color=COLOR["3"], lw=2, zorder=2)
    for e in eps:
        v = summ[e]["dev_macro_auc"]["values"]
        ax.scatter(
            [EP[e] + d for d in (-0.06, 0, 0.06)],
            v,
            s=36,
            color=COLOR["3"],
            alpha=0.45,
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
        m = summ[e]["dev_macro_auc"]["mean"]
        ax.scatter([EP[e]], [m], s=70, color=COLOR["3"], edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(
            f"{m:.4f}",
            (EP[e], m),
            xytext=(10, -4),
            textcoords="offset points",
            color=INK,
            fontsize=10,
        )
    ax.set_xticks([1.5, 3, 5], ["1.5 輪", "3 輪", "5 輪"])
    ax.set_xlim(1, 5.6)
    ax.set_ylabel("開發集 10 類平均 AUROC")
    ax.set_title(
        "練幾輪：開發集 10 類平均 AUROC（淡點＝各種子，深點＝3 種子平均）",
        fontsize=11,
        color=INK,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss(summ: dict, runs_by_ep: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    lo, hi = np.inf, -np.inf
    for ep in ("3", "5"):
        if ep not in runs_by_ep:
            continue
        for k, r in enumerate(runs_by_ep[ep]):
            t = r.train
            per = t["total_updates"] / EP[ep]
            st = np.asarray(t["step"][1:]) / per
            v = np.asarray(t["val"][1:], float)
            ax.plot(
                st,
                v,
                color=COLOR[ep],
                lw=2,
                alpha=0.85,
                label=f"{ep} 輪（3 種子）" if k == 0 else None,
            )
            i = int(np.argmin(v))
            ax.scatter(
                [st[i]], [v[i]], s=40, color=COLOR[ep], edgecolor="white", linewidth=1.5, zorder=4
            )
            keep = st >= 0.5
            lo, hi = min(lo, v[keep].min()), max(hi, v[keep].max())
    ax.set_ylim(lo - 0.01, hi + 0.01)
    ax.set_xlim(left=0.5)
    ax.set_xlabel("訓練了幾輪")
    ax.set_ylabel("驗證損失（300 窗，固定遮法）")
    ax.set_title(
        "驗證損失曲線（圓點＝每條線的最低點，也就是存下來的權重）",
        fontsize=11,
        color=INK,
        loc="left",
    )
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- README ----------


def f4(x):
    return f"{x:.4f}"


def pct(x):
    return f"{x * 100:.1f}%"


def ms(d, fmt=f4):
    return f"{fmt(d['mean'])} ± {fmt(d['sd'])}"


def readme(res: dict) -> str:
    s = res["summary"]
    L = [
        "# 2.2-23 老師練 5 輪對 3 輪（開發集）",
        "",
        f"{NOTE}。登記：[2.2-23](../../docs/steps/2.2-23-teacher-epochs.md)。"
        "程式：`scripts/teacher_epochs_20261222_eval.py`。",
        "",
        f"核對：{'✅ 通過' if res['checks']['ok'] else '❌ 不合'}（`epochs.json` 的 `checks`）。",
        "",
        "| 輪數 | 種子 0／1／2 開發集 10 類 AUROC | 平均 ± 標準差 | 偵測率 | 誤報率"
        " | 訓練時間（分） |",
        "|---|---|---|---|---|---|",
    ]
    for ep, x in s.items():
        v = "／".join(f4(a) for a in x["dev_macro_auc"]["values"])
        L.append(
            f"| {ep} | {v} | {ms(x['dev_macro_auc'])} | {ms(x['dev_tpr'], pct)} |"
            f" {ms(x['dev_fpr'], pct)} | {x['minutes']['mean']:.0f} |"
        )
    if "5_minus_3" in res:
        p = res["5_minus_3"]["macro_auc"]
        L += [
            "",
            f"**判定（5 輪 − 3 輪，開發集 10 類 AUROC）**：{p['mean']:+.4f}"
            f"（95% 區間 {p['ci95'][0]:+.4f}～{p['ci95'][1]:+.4f}）→ **{res['verdict']}**",
        ]
    L += ["", "逐類 AUROC（3 種子平均）：", ""]
    eps = list(s)
    L += ["| 類別 | " + " | ".join(f"{e} 輪" for e in eps) + " |", "|---" * (len(eps) + 1) + "|"]
    for c in s[eps[0]]["per_class_auc"]:
        L.append(
            f"| `{c}` | " + " | ".join(f4(s[e]["per_class_auc"][c]["mean"]) for e in eps) + " |"
        )
    L += [
        "",
        "驗證損失（各種子）：",
        "",
        "| 老師 | 最低點（步／輪） | 最低值 | 最後一步 | 最後的值 | 回升 | 訓練損失"
        " | 差距（驗證 − 訓練） | 顯存 | 被截斷 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in s.values():
        for name, c in zip(x["runs"], x["per_seed_curve"], strict=True):
            L.append(
                f"| `{name}` | {c['min_step']}／{c['min_epoch']:.2f} | {f4(c['min_val'])} |"
                f" {c['last_step']} | {f4(c['last_val'])} | {c['rise_last_minus_min']:+.4f} |"
                f" {f4(c['train_last_full'])} | {c['gap_last_full']:+.4f} |"
                f" {c['peak_gpu_gib']} GiB | {'是' if c['stopped_by_time'] else '否'} |"
            )
    L += [
        "",
        "訓練損失、差距用最後一個完整的 100 步區間（最後那個不滿 100 步的區間不用）。",
        "",
        "| 檔 | 內容 |",
        "|---|---|",
        "| `epochs.json` | 核對、設定核對、各輪數各種子的開發集指標和損失曲線、配對差 |",
        "| `epochs-dev-auc.png` | 輪數 vs 開發集 10 類 AUROC |",
        "| `val-loss.png` | 3 輪、5 輪的驗證損失曲線 |",
    ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", action="store_true", help="只用 1.5、3 輪核對（5 輪還沒跑完時）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    eps = ("1.5", "3") if a.check else ("1.5", "3", "5")
    runs_by_ep = {e: [Run(a.runs, n) for n in EPOCHS[e]] for e in eps}
    res = {"note": NOTE, "groups": {e: EPOCHS[e] for e in eps}, "checks": {}}
    ok = checks(runs_by_ep, res["checks"])
    print(f"核對 {'通過' if ok else '不合'}", flush=True)
    if not ok:
        (a.out / "checks.json").write_text(
            json.dumps(res["checks"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        raise SystemExit("核對不合，停止（見 checks.json）")
    if not a.check:
        res["config_check"] = config_check(runs_by_ep["5"], runs_by_ep["3"][0].cfg)
    res["summary"] = summarize(runs_by_ep)
    res["3_minus_1.5"] = compare(res["summary"], "3", "1.5")
    if not a.check:
        res["5_minus_3"] = compare(res["summary"], "5", "3")
        res["verdict"] = verdict(res["5_minus_3"]["macro_auc"])
    name = "check.json" if a.check else "epochs.json"
    (a.out / name).write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    plot_auc(res["summary"], a.out / "epochs-dev-auc.png")
    plot_loss(res["summary"], runs_by_ep, a.out / "val-loss.png")
    if not a.check:
        (a.out / "README.md").write_text(readme(res), encoding="utf-8")
    print("完成" + (f"：{res['verdict']}" if "verdict" in res else ""), flush=True)


if __name__ == "__main__":
    main()
