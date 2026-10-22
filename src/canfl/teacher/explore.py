"""S7b：老師的其他訓練方式（D22）。評估跟 S7 一樣：任務 A、B，加上 X1 沒看過的攻擊。

用法：uv run python -m canfl.teacher.explore [--stages t0,t1,...] [--seed 0]

階段（預設全部，照下面的順序，便宜的先做）：
  t0  公開資料上「拿掉一種攻擊」的交叉驗證（線性探測 F0–F5），用來正式挑 F2 或 F3
  t1  MLP 分類頭（F0、F2、F3、F4）
  t2  每個通道共用的分類頭（S7 的每通道特徵）
  t3  只用正常資料的異常偵測（訊息數、F2、每通道）
  t4  MOMENT 零樣本重建誤差
  t8  MOMENT small、base 的線性探測
  t5  在正常窗口上自監督適應（LoRA），再做探測和異常偵測
  t6  LoRA 監督微調
  t7  全參數微調
  t9  其他基礎模型（Chronos），在另一個 Python 環境抽特徵（見 chronos_embed）

每做完一組就寫進 ~/data/can-fl/outputs/s07b-results.json，中斷後重跑會跳過做過的組合。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import load_split
from canfl.teacher import anomaly
from canfl.teacher.heads import ChannelHead, MLPHead, fit_cv
from canfl.teacher.moment import BATCH, REVISION, SIZES, encode_both, load_moment
from canfl.teacher.probe import (
    ATTACKS,
    FEATURES,
    N_FOLDS,
    TASKS,
    LinearHead,
    _log,
    _moment_features,
    count_features,
    run_main,
    run_x1,
    score_held,
    score_task,
    windows_with_groups,
)

STAGES = ("t0", "t1", "t2", "t3", "t4", "t8", "t5", "t6", "t7", "t9")
# Chronos 要新版 transformers，裝在另一個環境（S7b 紀錄有版本）
CHRONOS_PYTHON = Path.home() / "envs" / "chronos" / "bin" / "python"
MLP_FEATURES = ("F0", "F2", "F3", "F4")
MLP_GRID = {"weight_decay": (1e-4, 1e-2), "hidden": (256,)}
CHANNEL_GRID = {"pool": ("max", "lse", "mean"), "hidden": (0, 64), "weight_decay": (1e-3,)}
# 微調太花時間，X1 先做最有資訊的 gear、RPM（S7 裡只有它們分得出差別）
FINETUNE_HELD = ("gear", "rpm", "dos", "fuzzy")


class Results:
    """結果檔：分階段存，每次寫入就存檔。設定一樣時接著上次的結果做。"""

    def __init__(self, path: Path, config: dict):
        self.path = path
        self.data = {"config": config}
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("config") == config:
                self.data = old
                done = {k: len(v) for k, v in old.items() if k != "config"}
                _log(f"接著上次的結果做：{done}")

    def has(self, stage: str, key: str) -> bool:
        return key in self.data.get(stage, {})

    def put(self, stage: str, key: str, value) -> None:
        self.data.setdefault(stage, {})[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.data, indent=1, ensure_ascii=False) + "\n"
        self.path.write_text(text, encoding="utf-8")


def timed(fn, *args, **kw) -> dict:
    t0 = time.perf_counter()
    r = fn(*args, **kw)
    r["fit_s"] = round(time.perf_counter() - t0, 1)
    return r


def headline(r: dict) -> str:
    if "held_out_detection" in r:
        return f"沒看過的攻擊抓到 {r['held_out_detection']}，誤報率 {r['false_positive_rate']}"
    if "five" in r:
        return f"五類 macro F1 {r['five']['macro_f1']}"
    if "binary" in r:
        return f"二分類 F1 {r['binary']['f1']}，誤報率 {r['binary']['false_positive_rate']}"
    return f"AUROC {r['auroc']}，F1 {r['f1']}，誤報率 {r['false_positive_rate']}"


def run_heads(stage: str, res: Results, x, x_test, meta, fit, prefix: str = "") -> None:
    """一種分類頭：任務 A、B，加上 X1 的四種攻擊。"""
    _, y, groups, y_test = meta
    for task in TASKS:
        key = f"{prefix}{task}"
        if not res.has(stage, key):
            r = timed(score_task, task, x, x_test, y, groups, y_test, fit)
            res.put(stage, key, r)
            _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")
    for held in ATTACKS:
        key = f"{prefix}x1-{held}"
        if not res.has(stage, key):
            r = timed(score_held, held, x, x_test, y, groups, y_test, fit)
            res.put(stage, key, r)
            _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")


def stage_t0(res, store, meta, **_):
    """公開資料上的 X1：分組交叉驗證，每一折拿掉 held 再訓練，看驗證折裡的 held 抓到多少。
    C 用 S7 X1 挑好的（那時也只看公開資料），不再重挑。"""
    s07 = json.loads((DATA / "outputs" / "s07-results.json").read_text(encoding="utf-8"))
    _, y, groups, _ = meta
    for feature, (_, build) in FEATURES.items():
        x = build(store["public"])
        for held in ATTACKS:
            key = f"{feature}-{held}"
            if res.has("t0", key):
                continue
            t0 = time.perf_counter()
            c = s07["x1"][key]["C"]
            k = CLASSES.index(held)
            hit = n_held = fp = n_normal = 0
            for tr, va in GroupKFold(N_FOLDS).split(x, y, groups):
                tr = tr[y[tr] != k]
                head = LinearHead(c, 2).fit(x[tr], (y[tr] != 0).astype(np.int64))
                pred = head.predict_proba(x[va])[:, 1] > 0.5
                hit += int(pred[y[va] == k].sum())
                n_held += int((y[va] == k).sum())
                fp += int(pred[y[va] == 0].sum())
                n_normal += int((y[va] == 0).sum())
            r = {
                "C": c,
                "held_out_detection": round(hit / max(n_held, 1), 4),
                "false_positive_rate": round(fp / max(n_normal, 1), 4),
                "fit_s": round(time.perf_counter() - t0, 1),
            }
            res.put("t0", key, r)
            det, fpr = r["held_out_detection"], r["false_positive_rate"]
            _log(f"t0 {key}：公開資料上抓到 {det}，誤報率 {fpr}")


def stage_t1(res, store, meta, **_):
    for feature in MLP_FEATURES:
        build = FEATURES[feature][1]

        def fit(x, t, g, n):
            return fit_cv(lambda **p: MLPHead(n, **p), MLP_GRID, x, t, g)

        run_heads("t1", res, build(store["public"]), build(store["test"]), meta, fit, f"{feature}-")


def stage_t2(res, store, meta, n_channels, **_):
    def fit(x, t, g, n):
        return fit_cv(lambda **p: ChannelHead(n, n_channels=n_channels, **p), CHANNEL_GRID, x, t, g)

    run_heads("t2", res, store["public"]["pc"], store["test"]["pc"], meta, fit, "F4-")


def anomaly_suite(stage, res, pub, test, meta, n_channels, prefix=""):
    """T3 的各種做法。pub、test 是特徵庫（c、m、pc）。"""
    _, y, groups, y_test = meta
    normal = y == 0
    g = groups[normal]

    def per_channel_counts(c):  # 訊息數排成 [窗口, 通道 × 2]：每個通道的整個窗口、最後 64 格
        return np.stack([c[:, :n_channels], c[:, n_channels:]], axis=2).reshape(len(c), -1)

    variants = {
        "F0-gauss": lambda: anomaly.window_scores(anomaly.Gaussian, pub["c"][normal], g, test["c"]),
        "F0-channel-gauss": lambda: anomaly.calibrated_max(
            *anomaly.channel_scores(
                anomaly.Gaussian,
                per_channel_counts(pub["c"][normal]),
                g,
                n_channels,
                per_channel_counts(test["c"]),
            )
        ),
        "F2-gauss": lambda: anomaly.window_scores(anomaly.Gaussian, pub["m"][normal], g, test["m"]),
        "F2-knn": lambda: anomaly.window_scores(anomaly.KNN, pub["m"][normal], g, test["m"]),
        "F4-channel-knn": lambda: anomaly.calibrated_max(
            *anomaly.channel_scores(anomaly.KNN, pub["pc"][normal], g, n_channels, test["pc"])
        ),
        "F4-channel-gauss": lambda: anomaly.calibrated_max(
            *anomaly.channel_scores(anomaly.Gaussian, pub["pc"][normal], g, n_channels, test["pc"])
        ),
    }
    for name, make in variants.items():
        key = f"{prefix}{name}"
        if prefix and name.startswith("F0"):
            continue  # 訊息數跟 MOMENT 無關，只在 t3 做一次
        if res.has(stage, key):
            continue
        t0 = time.perf_counter()
        normal_scores, test_scores = make()
        r = anomaly.evaluate_scores(normal_scores, test_scores, y_test)
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        res.put(stage, key, r)
        _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")


def stage_t3(res, store, meta, n_channels, **_):
    anomaly_suite("t3", res, store["public"], store["test"], meta, n_channels)


def stage_t4(res, store, meta, counts, feat_dir, n_channels, **_):
    starts = {p: store[p]["meta"][0] for p in store}
    errors = {}
    for part in ("public", "test"):
        path = feat_dir / f"{part}-recon.npz"
        if path.exists():
            with np.load(path) as z:
                if np.array_equal(z["starts"], starts[part]):
                    errors[part] = {"full": z["full"], "tail": z["tail"]}
                    continue
        _log(f"t4：用 MOMENT 重建 {part} 的 {len(starts[part])} 個窗口")
        model = load_moment(task="reconstruction")
        out = {"full": [], "tail": []}
        for i in range(0, len(starts[part]), BATCH):
            idx = starts[part][i : i + BATCH, None] + np.arange(512)
            x = torch.from_numpy(counts[idx].astype(np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for name, masked in (("full", False), ("tail", True)):
                    out[name].append(anomaly.reconstruction_errors(model, x, masked).cpu())
        errors[part] = {k: torch.cat(v).numpy() for k, v in out.items()}
        np.savez(path, starts=starts[part], **errors[part])
        del model
        torch.cuda.empty_cache()
    _, y, _, y_test = meta
    normal = y == 0
    for name in ("full", "tail"):
        pub, test = errors["public"][name][normal], errors["test"][name]
        for agg, (a, b) in {
            "mean": (pub.mean(axis=1), test.mean(axis=1)),
            "channel-max": anomaly.calibrated_max(pub, test),
        }.items():
            key = f"{name}-{agg}"
            if not res.has("t4", key):
                r = anomaly.evaluate_scores(a, b, y_test)
                res.put("t4", key, r)
                _log(f"t4 {key}：{headline(r)}")


def encoded_store(load, d: int, counts, store, path_of) -> dict:
    """用另一個模型重算 F2、每通道特徵，換掉特徵庫裡的 m、pc（訊息數不變）。
    load() 回傳模型，特徵已經存好時不會呼叫；d 是模型的 d_model。"""
    from canfl.teacher.moment import encode_windows

    model = None
    out = {}
    for part in ("public", "test"):
        starts = store[part]["meta"][0]
        path = path_of(part)
        feats = None
        if path.exists():
            with np.load(path) as z:
                if np.array_equal(z["starts"], starts):
                    feats = z["features"].astype(np.float32)
        if feats is None:
            _log(f"  算 {path.parent.name}/{path.name}（{len(starts)} 個窗口）")
            model = model or load()
            feats = encode_windows(model, counts, starts, encode_both)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, starts=starts, features=feats.astype(np.float16))
        out[part] = {**store[part], "m": feats[:, : 2 * d], "pc": feats[:, 2 * d :]}
    del model
    torch.cuda.empty_cache()
    return out


def probe_suite(stage, res, st, prefix):
    """在換過的特徵庫上做線性探測：F2、F4 × 任務 A、B，加 X1。"""
    for feature in ("F2", "F4"):
        for task in TASKS:
            key = f"{prefix}{task}-{feature}"
            if not res.has(stage, key):
                r = run_main(task, feature, st)
                res.put(stage, key, r)
                _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")
        for held in ATTACKS:
            key = f"{prefix}x1-{feature}-{held}"
            if not res.has(stage, key):
                r = run_x1(feature, held, st)
                res.put(stage, key, r)
                _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")


def stage_t8(res, store, counts, seed, **_):
    for size in ("small", "base"):
        rev = SIZES[size][1][:8]
        feat_dir = DATA / "features" / f"moment-{size}-{rev}-split{seed}"
        _log(f"t8：MOMENT-{size}")
        d = {"small": 512, "base": 768}[size]  # flan-t5-small、base 的寬度

        def load(size=size):
            return load_moment(size=size)

        st = encoded_store(load, d, counts, store, lambda p, f=feat_dir: f / f"{p}-both.npz")
        probe_suite("t8", res, st, f"{size}-")


def stage_t5(res, store, meta, counts, seed, n_channels, **_):
    from canfl.teacher.adapt import self_supervise

    feat_dir = DATA / "features" / f"moment-{REVISION[:8]}-ssl-split{seed}"
    starts, y, groups, _ = meta
    model = None
    if not all((feat_dir / f"{p}-both.npz").exists() for p in ("public", "test")):
        _log("t5：在公開資料的正常窗口上自監督適應")
        normal = y == 0
        model, info = self_supervise(counts, starts[normal], groups[normal], _log)
        res.put("t5", "ssl", info)
        keep = (".a", ".b")
        lora = {
            k: v.cpu()
            for k, v in model.state_dict().items()
            if k.endswith(keep) or k.startswith("head.")
        }
        ckpt = DATA / "checkpoints" / f"teacher-ssl-lora-split{seed}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(lora, ckpt)
    st = encoded_store(lambda: model, 1024, counts, store, lambda p: feat_dir / f"{p}-both.npz")
    model = None
    torch.cuda.empty_cache()
    probe_suite("t5", res, st, "")
    anomaly_suite("t5", res, st["public"], st["test"], meta, n_channels, prefix="anomaly-")


def stage_finetune(stage, mode, res, store, meta, counts, seed, **_):
    from canfl.teacher.adapt import finetune

    starts, y, groups, y_test = meta
    test_starts = store["test"]["meta"][0]

    def fit_for(save_as=None):
        def fit(x, t, g, n):
            head, chosen, info = finetune(counts, x, t, g, n, mode, _log, seed)
            if save_as:
                state = {k: v.to(torch.bfloat16).cpu() for k, v in head.net.state_dict().items()}
                if mode == "lora":  # LoRA 只存新增的部分和分類頭
                    keep = (".a", ".b")
                    state = {
                        k: v for k, v in state.items() if k.endswith(keep) or k.startswith("head.")
                    }
                path = DATA / "checkpoints" / f"teacher-{mode}-{save_as}-split{seed}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, path)
            return head, chosen, info

        return fit

    for task in TASKS:
        if not res.has(stage, task):
            _log(f"{stage}（{mode}）任務 {task}")
            name = "binary" if task == "A" else "5class"
            r = timed(score_task, task, starts, test_starts, y, groups, y_test, fit_for(name))
            res.put(stage, task, r)
            _log(f"{stage} {task}：{headline(r)}，{r['fit_s']} 秒")
            torch.cuda.empty_cache()
    for held in FINETUNE_HELD:
        key = f"x1-{held}"
        if not res.has(stage, key):
            _log(f"{stage}（{mode}）X1 拿掉 {held}")
            r = timed(score_held, held, starts, test_starts, y, groups, y_test, fit_for())
            res.put(stage, key, r)
            _log(f"{stage} {key}：{headline(r)}，{r['fit_s']} 秒")
            torch.cuda.empty_cache()


def stage_t6(**kw):
    stage_finetune("t6", "lora", **kw)


def stage_t7(**kw):
    stage_finetune("t7", "full", **kw)


def stage_t9(res, store, meta, seed, n_channels, **_):
    import canfl
    from canfl.teacher.chronos_embed import MODELS

    if not CHRONOS_PYTHON.exists():
        _log(f"t9：找不到 {CHRONOS_PYTHON}，跳過")
        return
    src = Path(canfl.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src)}
    for name, (_, revision, _) in MODELS.items():
        feat_dir = DATA / "features" / f"{name}-{revision[:8]}-split{seed}"
        feat_dir.mkdir(parents=True, exist_ok=True)
        st = {}
        for part in ("public", "test"):
            starts = store[part]["meta"][0]
            path = feat_dir / f"{part}-both.npz"
            fresh = path.exists() and np.array_equal(np.load(path)["starts"], starts)
            if not fresh:
                _log(f"t9：用 {name} 算 {part} 的 {len(starts)} 個窗口")
                np.save(feat_dir / f"{part}-starts.npy", starts)
                cmd = [str(CHRONOS_PYTHON), "-m", "canfl.teacher.chronos_embed", "--model", name]
                cmd += ["--starts", str(feat_dir / f"{part}-starts.npy"), "--out", str(path)]
                subprocess.run(cmd, env=env, check=True)
            with np.load(path) as z:
                d = int(z["d"])
                feats = z["features"].astype(np.float32)
            st[part] = {**store[part], "m": feats[:, : 2 * d], "pc": feats[:, 2 * d :]}
        probe_suite("t9", res, st, f"{name}-")
        anomaly_suite(
            "t9", res, st["public"], st["test"], meta, n_channels, prefix=f"{name}-anomaly-"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default=",".join(STAGES))
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    stages = args.stages.split(",")
    unknown = set(stages) - set(STAGES)
    if unknown:
        ap.error(f"不認得的階段：{unknown}")

    meta_json, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta_json["segments"]]
    feat_dir = DATA / "features" / f"moment-{REVISION[:8]}-split{args.seed}"
    store = {}
    for part in ("public", "test"):
        starts, y, groups = windows_with_groups(blocks, part, injected, attacks)
        store[part] = {
            "meta": (starts, y, groups),
            "c": count_features(counts, starts),
            "m": _moment_features(feat_dir / f"{part}.npz", counts, starts, per_channel=False),
            "pc": _moment_features(
                feat_dir / f"{part}-per-channel.npz", counts, starts, per_channel=True
            ),
        }
    starts, y, groups = store["public"]["meta"]
    meta = (starts, y, groups, store["test"]["meta"][1])
    config = {"revision": REVISION, "split_seed": args.seed, "version": 1}
    res = Results(DATA / "outputs" / "s07b-results.json", config)
    ctx = {
        "res": res,
        "store": store,
        "meta": meta,
        "counts": counts,
        "feat_dir": feat_dir,
        "seed": args.seed,
        "n_channels": counts.shape[1],
    }
    for stage in STAGES:
        if stage in stages:
            _log(f"== {stage} ==")
            globals()[f"stage_{stage}"](**ctx)
    _log(f"全部完成，結果在 {res.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
