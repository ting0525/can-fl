"""2.2-21：用定案老師的設定重做舊老師對照實驗的分析。

事前登記 docs/steps/2.2-21-teacher-rerun-final.md。

只讀主機打好的分數，在筆電用 CPU 算，不重新打分、不挑設定。指標和讀檔沿用 2.2-17 的
scripts/teacher_rerun_eval.py：
- 窗口分數：128 條窗口裡最高 5 條報文 NLL 的平均；監督式上限是 1－P(正常)。
  門檻＝各老師自己的校準集 q99。
- 每組跟定案老師同種子配對，差＝定案－對照，3 對的 t 分布 95% 區間（t = 4.303）。
- 判定：開發集 10 類平均和測試整體 AUROC 兩項區間都 > 0 → 定案設定較好；
  都 < 0 → 對照較好；其他看不出差別。
  監督式上限只報數字。只用 highway_long 另看 Moriano 偽裝 5 類 3 個種子是否都 > 0.664。
- 兩種分數算法（1－最大預測機率、排除填充報文）：定案老師 3 個種子現有的逐條分數重算，只報數字。
- Moriano 規則：13 段偽裝錄製（scripts/teacher_road_lit_eval.py）；
  拿掉位元組、只有 ID 的老師也算，只報數字。

    PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn \\
        python scripts/teacher_rerun_20261219_eval.py <ROAD> <快取> <runs> <輸出> \\
        [--only windows,captures]
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from canfl.teacher import road, screen

HERE = Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _module("teacher_rerun_eval")
lit = ev.lit

FINAL = ev.GROUPS["current"]
SEEDS = (0, 1, 2)
TGROUPS = ("seg1", "bert", "sup", "dyno", "hwy", "n9831", "m30", "m10", "lr5", "seg2")
LABEL = {
    "final": "定案老師",
    "seg1": "一次讀 128 條",
    "bert": "BERT",
    "sup": "用攻擊標籤訓練（監督式上限）",
    "dyno": "只用台架",
    "hwy": "只用 highway_long",
    "n9831": "只用 9,831 窗",
    "m30": "遮 30%",
    "m10": "遮 10%",
    "lr5": "學習率減半",
    "seg2": "每窗切 2 段",
    "nobytes": "拿掉位元組",
    "idonly": "只有 ID",
}
# 每組跟定案老師 config.json 應該只差這些欄位（2.2-21「要跑的實驗」）
EXPECTED = {
    "seg1": {"segments": 1, "batch": 4, "accum": 16},
    "bert": {"kind": "bert"},
    "dyno": {"train_source": "dyno"},
    "hwy": {"only_recs": "ambient_highway_street_driving_long"},
    "n9831": {"max_train": 9831},
    "m30": {"ratio": 0.3},
    "m10": {"ratio": 0.1},
    "lr5": {"lr": 5e-5},
    "seg2": {"segments": 2, "batch": 8, "accum": 8},
}
# 每次訓練本來就不同、不算設定差異的欄位
RUN_KEYS = {"name", "seed", "commit", "host", "gpu", "max_minutes", "train_windows", "val_windows"}
COMMIT = "ea97fd41404a38be0e7da948c62d09249c0ebe4a"
T975_DF2 = 4.303
MORIANO_REF = 0.664  # 我們重跑 Moriano 方法的偽裝 5 類（2.2-15）
VARIANTS = ("nll", "nll-nofill", "conf", "conf-nofill")


def run_name(g, s):
    return f"rr-{g}-s{s}-20261219"


def side_names(g):
    return [f"scr-data-ep3-{g}-s{s}-20261206" for s in SEEDS]


class SupModel:
    """監督式上限：scores-final.npz 直接存窗口分數 1－P(正常)。"""

    def __init__(self, runs: Path, name: str):
        self.name = name
        d = runs / name
        z = np.load(d / "scores-final.npz")
        self.thr = float(np.percentile(z["cal_score"], 99))
        self.cal_idx = z["cal_idx"]
        self.sets = {
            k: {
                "s": z[f"{k}_score"].astype(float),
                "idx": z[f"{k}_idx"],
                "lab": z[f"{k}_label"],
                "rec": z[f"{k}_rec"].astype(str),
            }
            for k in ("dev", "test")
        }
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.full_cfg = cfg
        self.cfg = {k: cfg.get(k) for k in ("seed", "commit", "gpu", "epochs", "lr", "per_class")}


def load_models(runs: Path):
    models, missing = {}, []
    for n in FINAL:
        models[n] = ev.Model(runs, n)
    for g in TGROUPS:
        for s in SEEDS:
            n = run_name(g, s)
            try:
                models[n] = SupModel(runs, n) if g == "sup" else ev.Model(runs, n)
            except FileNotFoundError:
                missing.append(n)
    return models, missing


def config_check(runs: Path, models: dict) -> dict:
    """每個對照老師：commit 對不對、跟定案老師的 config 差了哪些欄位、有沒有被時間截斷。"""
    base = json.loads((runs / FINAL[0] / "config.json").read_text(encoding="utf-8"))
    out = {}
    for g in TGROUPS:
        for s in SEEDS:
            n = run_name(g, s)
            if n not in models:
                continue
            cfg = json.loads((runs / n / "config.json").read_text(encoding="utf-8"))
            row = {"commit_ok": cfg.get("commit") == COMMIT, "seed_ok": cfg.get("seed") == s}
            if g != "sup":
                diff = {
                    k: cfg.get(k)
                    for k in set(base) | set(cfg)
                    if k not in RUN_KEYS and cfg.get(k) != base.get(k)
                }
                row["diff"] = diff
                row["diff_ok"] = diff == EXPECTED[g]
                row["gpu"] = cfg.get("gpu")
                tj = runs / n / "train.json"
                if tj.exists():
                    t = json.loads(tj.read_text(encoding="utf-8"))
                    row |= {k: t.get(k) for k in ("updates", "stopped_by_time", "best_val")}
            out[n] = row
    return out


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = float(d.mean())
    h = T975_DF2 * float(d.std(ddof=1)) / np.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "ci95": [m - h, m + h]}


def verdict(dev, test):
    if dev["ci95"][0] > 0 and test["ci95"][0] > 0:
        return "定案設定較好"
    if dev["ci95"][1] < 0 and test["ci95"][1] < 0:
        return "對照較好"
    return "看不出差別"


def windows_part(models: dict, runs: Path, out: dict):
    ref = models[FINAL[0]]
    for m in models.values():
        for key in ("dev", "test"):
            assert (m.sets[key]["idx"] == ref.sets[key]["idx"]).all(), (m.name, key)
        assert (np.sort(m.cal_idx) == np.sort(ref.cal_idx)).all(), (m.name, "cal")
    res = {"threshold_rule": "各老師自己的校準集 8,334 窗 q99"}
    for key in ("dev", "test"):
        normal, _, by_cls = ev.split_index(ref, key)
        res[key] = {
            "n_normal": len(normal),
            "classes": {k: len(v) for k, v in by_cls.items()},
            "models": {
                n: ev.metrics(m.sets[key]["s"], m.thr, normal, by_cls, True) | {"threshold": m.thr}
                for n, m in models.items()
            },
        }
    comp = {}
    for g in TGROUPS:
        names = [run_name(g, s) for s in SEEDS]
        if not all(n in models for n in names):
            continue
        row = {}
        for key, metric in (
            ("dev", "macro_auc"),
            ("test", "pooled_auc"),
            ("test", "macro_auc"),
            ("test", "masq5_auc"),
            ("test", "tpr"),
            ("test", "fpr"),
        ):
            f = [res[key]["models"][n][metric] for n in FINAL]
            v = [res[key]["models"][n][metric] for n in names]
            row[f"{key}_{metric}"] = paired(f, v) | {"final": f, "variant": v}
        if g != "sup":
            row["verdict"] = verdict(row["dev_macro_auc"], row["test_pooled_auc"])
        comp[g] = row
    res["paired"] = comp
    res["config_check"] = config_check(runs, models)
    res["score_variants"] = score_variants(runs, ref)
    out["windows"] = res


def load_full(run_dir: Path, key: str) -> dict:
    """同 teacher_rerun_eval.load_set 的找檔順序，但把 nll、conf、填充旗標都讀出來。"""
    if key == "test" and (run_dir / "msgscores-ep3-test-part0.npz").exists():
        parts = [np.load(run_dir / f"msgscores-ep3-test-part{i}.npz") for i in range(3)]
        return {
            k: np.concatenate([p[f"test_{k}"] for p in parts])
            for k in ("nll", "conf", "fff", "idx", "label", "rec")
        }
    for f in (
        "msgscores-final.npz",
        "msgscores-rerun-test-20261203.npz",
        "msgscores-road-student-confirmation-20261129.npz",
        "msgscores-dev.npz",
    ):
        p = run_dir / f
        if p.exists():
            z = np.load(p)
            if f"{key}_nll" in z.files:
                return {k: z[f"{key}_{k}"] for k in ("nll", "conf", "fff", "idx", "label", "rec")}
    raise FileNotFoundError(f"{run_dir.name}: 沒有 {key} 的分數")


def variant_scores(z: dict, variant: str) -> np.ndarray:
    msg = z["conf" if variant.startswith("conf") else "nll"]
    return screen.window_scores(msg, z["fff"] if variant.endswith("nofill") else None)


def score_variants(runs: Path, ref) -> dict:
    """定案老師 3 個種子：四種窗口分數。排除填充後沒有有效報文的窗口是 NaN，不計（另報涵蓋率）。"""
    out = {}
    for n in FINAL:
        d = runs / n
        cal = load_full(d, "cal")
        sets = {k: load_full(d, k) for k in ("dev", "test")}
        out[n] = {}
        for v in VARIANTS:
            c = variant_scores(cal, v)
            thr = float(np.nanpercentile(c, 99))
            row = {}
            for key, z in sets.items():
                assert (z["idx"] == ref.sets[key]["idx"]).all(), (n, key)
                s = variant_scores(z, v)
                ok = ~np.isnan(s)
                normal, _, by_cls = ev.split_index(ref, key)
                normal = normal[ok[normal]]
                by_cls = {k: i[ok[i]] for k, i in by_cls.items() if ok[i].any()}
                row[key] = ev.metrics(np.nan_to_num(s), thr, normal, by_cls) | {
                    "coverage": float(ok.mean())
                }
            out[n][v] = row
    return out


def captures_part(runs: Path, raw: str, cache: str, out: dict):
    t0 = time.time()
    segs = road.load_segments(Path(raw), cache=Path(cache))
    root = Path(raw) / "road" if (Path(raw) / "road").is_dir() else Path(raw)
    meta = json.loads((root / "attacks" / "capture_metadata.json").read_text(encoding="utf-8"))
    names = (
        list(FINAL)
        + [run_name(g, s) for g in TGROUPS if g != "sup" for s in SEEDS]
        + side_names("nobytes")
        + side_names("idonly")
    )
    res = {}
    for n in names:
        if not (runs / n / "capture-nll").is_dir():
            continue
        d = ev.load_caps(segs, meta, runs / n)
        masq = sorted(k for k, c in d.caps.items() if c["kind"].startswith("masq_"))
        if len(masq) != 13:
            print("略過（偽裝錄製不是 13 段）", n, len(masq))
            continue
        r = lit.moriano(d, "max")
        res[n] = {"masq_recordings": len(masq), "moriano": r}
        print(n, round(r["mean_over_categories"], 4), f"{time.time() - t0:.0f} s", flush=True)
    hwy_names = [run_name("hwy", s) for s in SEEDS]
    hwy = [res[n]["moriano"]["mean_over_categories"] for n in hwy_names if n in res]
    out["captures"] = res
    out["hwy_vs_moriano"] = {
        "reference": MORIANO_REF,
        "values": hwy,
        "all_above": len(hwy) == 3 and all(v > MORIANO_REF for v in hwy),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("cache")
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--only", default="windows,captures")
    a = ap.parse_args()
    runs = Path(a.runs)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in a.only.split(","):
        out = {"preregistration": "docs/steps/2.2-21-teacher-rerun-final.md", "labels": LABEL}
        if part == "windows":
            models, missing = load_models(runs)
            out["missing"] = missing
            windows_part(models, runs, out)
        elif part == "captures":
            captures_part(runs, a.raw, a.cache, out)
        (out_dir / f"{part}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print("wrote", out_dir / f"{part}.json")


if __name__ == "__main__":
    main()
