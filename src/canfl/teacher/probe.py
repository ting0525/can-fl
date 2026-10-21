"""S7：MOMENT 線性探測。本體不動，只在特徵上訓練分類頭（邏輯迴歸）。

用法：uv run python -m canfl.teacher.probe [--processed 目錄] [--seed 0]

1. 公開、測試兩份資料切成老師窗口（512 格，每 64 格一個，標註看最後 64 格，D17），
   用 MOMENT 轉成特徵，存在 ~/data/can-fl/features/，下次直接讀。
2. 幾種特徵組合各訓練一個邏輯迴歸（在 GPU 上解）。正則化強度只在公開資料上用分組交叉驗證挑：
   同一段連續時間的窗口放同一組，免得重疊的窗口一邊在訓練、一邊在驗證。
3. 在測試集上算各類 F1、誤報率，結果存在 ~/data/can-fl/outputs/s07-probe.json。
4. 含 MOMENT 的組合裡，交叉驗證最好的那組存成老師的分類頭，S11 做知識包時用。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from canfl.data.preprocess import CLASSES, DATA, load_processed
from canfl.data.split import TARGET_BINS, TEACHER_BINS, load_split, make_windows, select
from canfl.teacher.moment import REVISION

CS = (0.001, 0.01, 0.1, 1.0)
N_FOLDS = 5
# 特徵組合：m 是 MOMENT 特徵（前半是整個窗口的平均，後半是最後 64 格），c 是訊息數
VARIANTS = {
    "counts": lambda m, c: c,
    "moment-whole": lambda m, c: m[:, : m.shape[1] // 2],
    "moment": lambda m, c: m,
    "moment+counts": lambda m, c: np.hstack([m, c]),
}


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


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(CLASSES)))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    normal = y_true == 0
    return {
        "macro_f1": round(float(f1.mean()), 4),
        "f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1, strict=True)},
        # 誤報率：正常的窗口被判成任何一種攻擊；偵測率：攻擊窗口被判成任何一種攻擊
        "false_positive_rate": round(float((y_pred[normal] != 0).mean()), 4),
        "detection_rate": round(float((y_pred[~normal] != 0).mean()), 4),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


class LinearHead:
    """多類邏輯迴歸，先標準化特徵，加 L2 正則化。

    目標函數跟 sklearn 的 LogisticRegression(C) 一樣（截距不正則化），改用 PyTorch 的 L-BFGS
    在 GPU 上解：sklearn 在 CPU 上解 2000 維的特徵太慢，S7 第一次跑了 16 分鐘只做完一半。
    """

    def __init__(self, c: float, max_iter: int = 1000):
        self.c = c
        self.max_iter = max_iter

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LinearHead":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        xs = torch.tensor((x - self.mean) / self.scale, dtype=torch.float64, device=dev)
        ys = torch.tensor(y, device=dev)
        w = torch.zeros(
            len(CLASSES), x.shape[1], dtype=torch.float64, device=dev, requires_grad=True
        )
        b = torch.zeros(len(CLASSES), dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS(
            [w, b],
            max_iter=self.max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-12,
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

    def predict(self, x: np.ndarray) -> np.ndarray:
        return predict_proba(self.params(), x).argmax(axis=1)


def fit_probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple:
    """用分組交叉驗證挑 C，再用全部公開資料訓練。回傳 (模型, C, 各 C 的交叉驗證分數)。"""
    scores = {}
    for c in CS:
        f1s = [
            f1_score(y[va], LinearHead(c).fit(x[tr], y[tr]).predict(x[va]), average="macro")
            for tr, va in GroupKFold(N_FOLDS).split(x, y, groups)
        ]
        scores[c] = round(float(np.mean(f1s)), 4)
        print(f"  C={c}：交叉驗證 macro F1 {scores[c]}", flush=True)
    best = max(scores, key=scores.get)
    return LinearHead(best).fit(x, y), best, scores


def save_head(path: Path, head: LinearHead, variant: str) -> None:
    """存成 npz（不用 pickle），S11 用 predict_proba 讀回來算軟標籤。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **head.params(), variant=variant)


def predict_proba(head, x: np.ndarray) -> np.ndarray:
    z = ((x - head["mean"]) / head["scale"]) @ head["coef"].T + head["intercept"]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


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

    data = {}
    for part in ("public", "test"):
        starts, y, groups = windows_with_groups(blocks, part, injected, attacks)
        m = _moment_features(feat_dir / f"{part}.npz", counts, starts)
        data[part] = (m, count_features(counts, starts), y, groups)
        print(f"{part}：{len(y)} 個窗口，各類 {np.bincount(y, minlength=len(CLASSES)).tolist()}")

    results = {"revision": REVISION, "split_seed": args.seed, "variants": {}}
    for name, build in VARIANTS.items():
        t0 = time.perf_counter()
        m, c, y, groups = data["public"]
        head, best_c, cv = fit_probe(build(m, c), y, groups)
        m, c, y, _ = data["test"]
        r = {"dim": build(m, c).shape[1], "C": best_c, "cv_macro_f1": cv}
        r["test"] = evaluate(y, head.predict(build(m, c)))
        r["fit_s"] = round(time.perf_counter() - t0, 1)
        results["variants"][name] = r
        print(f"{name}：C={best_c}，交叉驗證 {cv[best_c]}，測試 macro F1 {r['test']['macro_f1']}")
        if name != "counts":
            r["head"] = head

    # 老師要用 MOMENT，所以只在含 MOMENT 的組合裡挑；用交叉驗證分數挑，不看測試集
    teacher = max(
        (n for n in VARIANTS if n != "counts"),
        key=lambda n: results["variants"][n]["cv_macro_f1"][results["variants"][n]["C"]],
    )
    results["teacher"] = teacher
    save_head(
        DATA / "checkpoints" / f"teacher-head-split{args.seed}.npz",
        results["variants"][teacher]["head"],
        teacher,
    )
    for r in results["variants"].values():
        r.pop("head", None)

    out = DATA / "outputs" / "s07-probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_report(results)
    print(f"\n輸出在 {out}")
    return 0


def _moment_features(path: Path, counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z["starts"], starts):
                return z["features"]
    from canfl.teacher.moment import encode_windows, load_moment

    print(f"用 MOMENT 算 {path.stem} 的特徵（{len(starts)} 個窗口）", flush=True)
    t0 = time.perf_counter()
    feats = encode_windows(load_moment(), counts, starts)
    print(f"  完成，{time.perf_counter() - t0:.0f} 秒", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, starts=starts, features=feats)
    return feats


def _print_report(results: dict) -> None:
    print("\n| 特徵 | 維度 | C | macro F1 | " + " | ".join(CLASSES) + " | 誤報率 | 偵測率 |")
    print("|---" * (7 + len(CLASSES)) + "|")
    for name, r in results["variants"].items():
        t = r["test"]
        f1 = " | ".join(f"{t['f1'][c]:.4f}" for c in CLASSES)
        print(
            f"| {name} | {r['dim']} | {r['C']} | {t['macro_f1']:.4f} | {f1} "
            f"| {t['false_positive_rate']:.4f} | {t['detection_rate']:.4f} |"
        )
    teacher = results["teacher"]
    print(f"\n老師用 {teacher}。測試集混淆矩陣（列是真實、欄是預測，順序 {CLASSES}）：")
    for row in results["variants"][teacher]["test"]["confusion"]:
        print("  ", row)


if __name__ == "__main__":
    sys.exit(main())
