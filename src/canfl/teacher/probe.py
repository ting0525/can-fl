"""S7：MOMENT 線性探測。本體不動，只在特徵上訓練線性分類頭（邏輯迴歸）。

用法：uv run python -m canfl.teacher.probe [--processed 目錄] [--seed 0]

1. 兩種任務（TASKS）× 六種特徵（FEATURES），共 12 組。
2. X1 沒看過的攻擊：二分類，訓練時拿掉一種攻擊，看測試時它會不會被判成攻擊。每種特徵 × 4 種攻擊。
3. 兩種任務各挑一個含 MOMENT 的特徵當老師（看交叉驗證，不看測試集），存分類頭給 S11 用。

窗口是公開、測試兩份資料的老師窗口（512 格，每 64 格一個，標註看最後 64 格，D17）。
C 只在公開資料上用分組交叉驗證挑：同一段連續時間的窗口放同一組，免得重疊的窗口一邊在訓練、
一邊在驗證。每做完一組就寫進 ~/data/can-fl/outputs/s07-results.json，中斷後重跑會跳過做過的組合。
MOMENT 特徵存在 ~/data/can-fl/features/，下次直接讀。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import TARGET_BINS, TEACHER_BINS, load_split, make_windows, select
from canfl.teacher.moment import REVISION

CS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
N_FOLDS = 5
ATTACKS = CLASSES[1:]
TASKS = {"A": "二分類：正常／攻擊", "B": "五類：正常、DoS、Fuzzy、gear、RPM"}
# s 是特徵庫：m 是 MOMENT 通道平均（前半整個窗口、後半最後 64 格），
# pc 是 MOMENT 每個通道各自的最後 64 格，c 是訊息數
FEATURES = {
    "F0": ("只用訊息數", lambda s: s["c"]),
    "F1": ("MOMENT 通道平均，整個窗口", lambda s: s["m"][:, : s["m"].shape[1] // 2]),
    "F2": ("MOMENT 通道平均，整個窗口＋最後 64 格", lambda s: s["m"]),
    "F3": ("F2＋訊息數", lambda s: np.hstack([s["m"], s["c"]])),
    "F4": ("MOMENT 每個通道分開，最後 64 格", lambda s: s["pc"]),
    "F5": ("F4＋訊息數", lambda s: np.hstack([s["pc"], s["c"]])),
}
MOMENT_FEATURES = ("F1", "F2", "F3", "F4", "F5")


def windows_with_groups(blocks, part, injected, attacks):
    """切老師窗口，同時回傳每個窗口屬於哪一段連續時間（交叉驗證分組用）。"""
    starts, labels, groups = [], [], []
    for g, r in enumerate(select(blocks, part)):
        s, y = make_windows([r], injected, attacks, TEACHER_BINS)
        starts.append(s)
        labels.append(y)
        groups.append(np.full(len(s), g))
    return np.concatenate(starts), np.concatenate(labels), np.concatenate(groups)


def count_features(counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """各通道在整個窗口和最後 64 格的平均訊息數。MOMENT 會把每個通道在窗口內正規化，
    絕對數量會消失（S6），這組特徵把它補回來。"""
    w = counts[starts[:, None] + np.arange(TEACHER_BINS)].astype(np.float32)
    return np.concatenate([w.mean(axis=1), w[:, -TARGET_BINS:].mean(axis=1)], axis=1)


class LinearHead:
    """多類邏輯迴歸，先標準化特徵，加 L2 正則化。

    目標函數跟 sklearn 的 LogisticRegression(C) 一樣（截距不正則化），改用 PyTorch 的 L-BFGS
    在 GPU 上以 float32 解：sklearn 在 CPU 上解 2000 維的特徵太慢，家用顯卡的 float64 也很慢。
    """

    def __init__(self, c: float, n_classes: int = len(CLASSES), max_iter: int = 1000):
        self.c = c
        self.n_classes = n_classes
        self.max_iter = max_iter

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LinearHead":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
        self.scale[self.scale == 0] = 1.0
        xs = torch.tensor((x - self.mean) / self.scale, dtype=torch.float32, device=dev)
        ys = torch.tensor(y, device=dev)
        w = torch.zeros(self.n_classes, x.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(self.n_classes, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS(
            [w, b],
            max_iter=self.max_iter,
            tolerance_grad=1e-6,
            tolerance_change=1e-10,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        # C·Σ交叉熵 + ½‖W‖² 除以樣本數，最佳解不變，數值比較好收斂
        def closure():
            opt.zero_grad()
            ce = torch.nn.functional.cross_entropy(xs @ w.T + b, ys)
            loss = ce + (w**2).sum() / (2 * self.c * len(ys))
            loss.backward()
            return loss

        opt.step(closure)
        self.coef = w.detach().cpu().numpy()
        self.intercept = b.detach().cpu().numpy()
        return self

    def params(self) -> dict:
        return {
            "mean": self.mean,
            "scale": self.scale,
            "coef": self.coef,
            "intercept": self.intercept,
        }

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return predict_proba(self.params(), x)


def predict_proba(head, x: np.ndarray) -> np.ndarray:
    z = ((x - head["mean"]) / head["scale"]) @ head["coef"].T + head["intercept"]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def fit_probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int) -> tuple:
    """用分組交叉驗證挑 C，再用全部資料訓練。回傳 (模型, C, 各 C 的交叉驗證分數)。

    二分類看攻擊類的 F1，多類看 macro F1。
    """
    average = "binary" if n_classes == 2 else "macro"
    scores = {}
    for c in CS:
        f1s = []
        for tr, va in GroupKFold(N_FOLDS).split(x, y, groups):
            head = LinearHead(c, n_classes).fit(x[tr], y[tr])
            pred = head.predict_proba(x[va]).argmax(axis=1)
            f1s.append(f1_score(y[va], pred, average=average, zero_division=0))
        scores[c] = round(float(np.mean(f1s)), 4)
    best = max(scores, key=scores.get)
    return LinearHead(best, n_classes).fit(x, y), best, scores


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """五類的指標。誤報率：正常窗口被判成任何一種攻擊；偵測率：攻擊窗口被判成任何一種攻擊。"""
    labels = list(range(len(CLASSES)))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    normal = y_true == 0
    return {
        "macro_f1": round(float(f1.mean()), 4),
        "f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1, strict=True)},
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "false_positive_rate": round(float((y_pred[normal] != 0).mean()), 4),
        "detection_rate": round(float((y_pred[~normal] != 0).mean()), 4),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def binary_metrics(y5: np.ndarray, attack_pred: np.ndarray, attack_score: np.ndarray) -> dict:
    """二分類的指標。y5 是五類的真實標籤，用來算每種攻擊各自被抓到的比例。"""
    truth = y5 != 0
    tp = int((attack_pred & truth).sum())
    fp = int((attack_pred & ~truth).sum())
    fn = int((~attack_pred & truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(fp / max(int((~truth).sum()), 1), 4),
        "false_positives": fp,
        "false_negatives": fn,
        "auroc": round(float(roc_auc_score(truth, attack_score)), 5),
        "detection_by_attack": {
            a: round(float(attack_pred[y5 == k + 1].mean()), 4) for k, a in enumerate(ATTACKS)
        },
    }


def score_task(task, x, x_test, y, groups, y_test, fit=None) -> dict:
    """公開資料上訓練、測試集上評估。

    fit(x, 目標, 分組, 類別數) 回傳 (模型, 挑中的超參數, 交叉驗證分數)，預設是線性探測
    （fit_probe）。S7b 換成其他分類頭或微調，評估方式不變。
    """
    n_classes = 2 if task == "A" else len(CLASSES)
    target = (y != 0).astype(np.int64) if task == "A" else y
    head, chosen, cv = (fit or fit_probe)(x, target, groups, n_classes)
    proba = head.predict_proba(x_test)
    r = {"dim": x.shape[1] if x.ndim > 1 else None, "chosen": chosen, "cv": cv}
    if task == "A":
        r["binary"] = binary_metrics(y_test, proba.argmax(axis=1) == 1, proba[:, 1])
    else:
        pred = proba.argmax(axis=1)
        r["five"] = evaluate(y_test, pred)
        auroc = roc_auc_score(y_test, proba, multi_class="ovr")
        r["five"]["auroc_ovr"] = round(float(auroc), 5)
        # B→A：五類的結果合併成二分類，不另外訓練
        r["binary"] = binary_metrics(y_test, pred != 0, 1 - proba[:, 0])
    return r


def score_held(held, x, x_test, y, groups, y_test, fit=None) -> dict:
    """X1：訓練時拿掉 held 這種攻擊（二分類），看測試時它會不會被判成攻擊。fit 同 score_task。"""
    k = CLASSES.index(held)
    keep = y != k
    target = (y[keep] != 0).astype(np.int64)
    head, chosen, cv = (fit or fit_probe)(x[keep], target, groups[keep], 2)
    proba = head.predict_proba(x_test)
    pred = proba[:, 1] > 0.5
    seen = (y_test != 0) & (y_test != k)
    pair = (y_test == 0) | (y_test == k)
    auroc = roc_auc_score(y_test[pair] == k, proba[pair, 1])
    return {
        "chosen": chosen,
        "cv": cv,
        "held_out_detection": round(float(pred[y_test == k].mean()), 4),
        "seen_detection": round(float(pred[seen].mean()), 4),
        "false_positive_rate": round(float(pred[y_test == 0].mean()), 4),
        # 只看正常和沒看過的那種攻擊：攻擊分數能不能把兩者排開
        "auroc_normal_vs_held": round(float(auroc), 5),
    }


def run_main(task: str, feature: str, store: dict) -> dict:
    """一組任務 × 特徵：公開資料上挑 C、訓練，測試集上評估。"""
    t0 = time.perf_counter()
    build = FEATURES[feature][1]
    _, y, groups = store["public"]["meta"]
    _, y_test, _ = store["test"]["meta"]
    s = score_task(task, build(store["public"]), build(store["test"]), y, groups, y_test)
    r = {"task": task, "feature": feature, "dim": s.pop("dim"), "C": s.pop("chosen"), **s}
    r["fit_s"] = round(time.perf_counter() - t0, 1)
    return r


def run_x1(feature: str, held: str, store: dict) -> dict:
    """X1：線性探測版。"""
    t0 = time.perf_counter()
    build = FEATURES[feature][1]
    _, y, groups = store["public"]["meta"]
    _, y_test, _ = store["test"]["meta"]
    s = score_held(held, build(store["public"]), build(store["test"]), y, groups, y_test)
    r = {"feature": feature, "held_out": held, "C": s.pop("chosen"), **s}
    r["fit_s"] = round(time.perf_counter() - t0, 1)
    return r


def save_head(path: Path, head: LinearHead, task: str, feature: str) -> None:
    """存成 npz（不用 pickle），S11 用 predict_proba 讀回來算軟標籤。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **head.params(), task=task, feature=feature, c=head.c)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # 輸出到檔案時也逐行寫出，中途看得到進度

    meta, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / f"split-seed{args.seed}.json")
    attacks = [s["attack"] for s in meta["segments"]]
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
        _log(f"{part}：{len(y)} 個窗口，各類 {np.bincount(y, minlength=len(CLASSES)).tolist()}")

    out = DATA / "outputs" / "s07-results.json"
    config = {"revision": REVISION, "split_seed": args.seed, "Cs": list(CS), "folds": N_FOLDS}
    results = {"config": config, "main": {}, "x1": {}}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old.get("config") == config:
            results = old
            _log(f"接著上次的結果做：已完成 {len(old['main'])} 組、X1 {len(old['x1'])} 組")

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    for task in TASKS:
        for feature in FEATURES:
            key = f"{task}-{feature}"
            if key in results["main"]:
                continue
            r = run_main(task, feature, store)
            results["main"][key] = r
            save()
            score = r["binary"]["f1"] if task == "A" else r["five"]["macro_f1"]
            _log(f"{key}：C={r['C']}，交叉驗證 {_cv_best(r)}，測試 {score}，{r['fit_s']} 秒")
    for feature in FEATURES:
        for held in ATTACKS:
            key = f"{feature}-{held}"
            if key in results["x1"]:
                continue
            r = run_x1(feature, held, store)
            results["x1"][key] = r
            save()
            _log(f"X1 {key}：沒看過的攻擊抓到 {r['held_out_detection']}，{r['fit_s']} 秒")

    # 老師：含 MOMENT 的特徵裡，交叉驗證最好的那個（不看測試集）
    results["teachers"] = {}
    _, y, _ = store["public"]["meta"]
    for task in TASKS:
        best = max((results["main"][f"{task}-{f}"] for f in MOMENT_FEATURES), key=_cv_best)
        n_classes = 2 if task == "A" else len(CLASSES)
        target = (y != 0).astype(np.int64) if task == "A" else y
        x = FEATURES[best["feature"]][1](store["public"])
        head = LinearHead(best["C"], n_classes).fit(x, target)
        name = "binary" if task == "A" else "5class"
        path = DATA / "checkpoints" / f"teacher-head-{name}-split{args.seed}.npz"
        save_head(path, head, task, best["feature"])
        results["teachers"][task] = {"feature": best["feature"], "C": best["C"], "head": str(path)}
        _log(f"老師（任務 {task}）：{best['feature']}，C={best['C']}，存在 {path}")
    save()
    _log(f"全部完成，結果在 {out}")
    return 0


def _cv_best(r: dict) -> float:
    return max(r["cv"].values())


def _moment_features(
    path: Path, counts: np.ndarray, starts: np.ndarray, per_channel: bool
) -> np.ndarray:
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z["starts"], starts):
                return z["features"].astype(np.float32)
    from canfl.teacher.moment import encode, encode_per_channel, encode_windows, load_moment

    _log(f"用 MOMENT 算 {path.stem} 的特徵（{len(starts)} 個窗口）")
    t0 = time.perf_counter()
    model = load_moment()
    feats = encode_windows(model, counts, starts, encode_per_channel if per_channel else encode)
    del model
    torch.cuda.empty_cache()
    _log(f"  完成，{time.perf_counter() - t0:.0f} 秒")
    path.parent.mkdir(parents=True, exist_ok=True)
    # 每個通道分開的特徵約 3 萬維，存成 float16
    np.savez(path, starts=starts, features=feats.astype(np.float16) if per_channel else feats)
    return feats


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")


if __name__ == "__main__":
    sys.exit(main())
