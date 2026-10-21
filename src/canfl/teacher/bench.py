"""S6：在 GPU 上試跑 MOMENT，量顯存和速度。

用法：uv run python -m canfl.teacher.bench [--processed 目錄] [--n 512]
從公開資料隨機取 n 個老師窗口，用 fp32 和 bf16、不同的批次大小各跑一遍。
結果印成表格，也存到 ~/data/can-fl/outputs/s06-bench.json。
"""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from canfl.data.preprocess import DATA, load_processed
from canfl.data.split import TEACHER_BINS, load_split, make_windows, select
from canfl.teacher.moment import MODEL_ID, REVISION, encode, load_moment

BATCH_SIZES = (8, 16, 32, 64, 128)
PRECISIONS = {"bf16": torch.bfloat16, "fp32": None}
GIB = 2**30
# WSL 上顯存不夠時，驅動不會報錯，而是借系統記憶體來用，速度掉很多，還會擠到桌機的記憶體。
# 所以用上一個批次的用量推估下一個（批次加倍，模型以外的用量也加倍），超過可用顯存的這個比例就不跑
VRAM_BUDGET = 0.9


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", type=Path, default=DATA / "outputs" / "s06-bench.json")
    args = ap.parse_args(argv)

    meta, counts, injected = load_processed(args.processed)
    blocks = load_split(args.processed / "split-seed0.json")
    attacks = [s["attack"] for s in meta["segments"]]
    starts, _ = make_windows(select(blocks, "public"), injected, attacks, TEACHER_BINS)
    pick = np.sort(np.random.default_rng(0).choice(len(starts), args.n, replace=False))
    x = torch.from_numpy(counts[starts[pick, None] + np.arange(TEACHER_BINS)].astype(np.float32))

    free, total = torch.cuda.mem_get_info()
    t0 = time.perf_counter()
    model = load_moment()
    torch.cuda.synchronize()
    result = {
        "model": MODEL_ID,
        "revision": REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_free_before_gib": round(free / GIB, 2),
        "gpu_total_gib": round(total / GIB, 2),
        "load_s": round(time.perf_counter() - t0, 1),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "weights_gib": round(torch.cuda.memory_allocated() / GIB, 2),
        "windows": args.n,
        "channels": x.shape[2],
        "runs": [],
    }

    weights = torch.cuda.memory_allocated()
    feats = {}
    for name, dtype in PRECISIONS.items():
        reserved = None
        for batch in BATCH_SIZES:
            if reserved is not None and weights + 2 * (reserved - weights) > VRAM_BUDGET * free:
                run = {"precision": name, "batch": batch, "skipped": "推估會超過顯存"}
            else:
                try:
                    f, sec, peak, reserved = _run(model, x, batch, dtype)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    run = {"precision": name, "batch": batch, "skipped": "顯存不足"}
                else:
                    feats[name] = f
                    run = {
                        "precision": name,
                        "batch": batch,
                        "windows_per_s": round(args.n / sec, 1),
                        "peak_allocated_gib": round(peak / GIB, 2),
                        "peak_reserved_gib": round(reserved / GIB, 2),
                    }
            result["runs"].append(run)
            print(run, flush=True)
            if "skipped" in run:
                break

    a, b = feats["fp32"], feats["bf16"]
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    result["feature_dim"] = a.shape[1]
    result["bf16_vs_fp32_cosine"] = {
        "mean": round(cos.mean().item(), 5),
        "min": round(cos.min().item(), 5),
    }
    result["finite"] = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    # 特徵在不同窗口之間有沒有變化；全部一樣代表輸入或正規化出了問題
    result["dims_varying"] = round((a.std(dim=0) > 1e-6).float().mean().item(), 4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    _print_report(result)
    print(f"\n輸出在 {args.out}")
    return 0


def _run(model, x: torch.Tensor, batch: int, dtype) -> tuple[torch.Tensor, float, int, int]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    amp = torch.autocast("cuda", dtype=dtype) if dtype else contextlib.nullcontext()
    with amp:
        encode(model, x[:batch].cuda())  # 暖機，不計時
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = [encode(model, x[i : i + batch].cuda()).cpu() for i in range(0, len(x), batch)]
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
    return torch.cat(out), sec, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()


def _print_report(r: dict) -> None:
    keys = [
        "model",
        "gpu",
        "gpu_free_before_gib",
        "load_s",
        "params_m",
        "weights_gib",
        "feature_dim",
    ]
    for k in keys + ["bf16_vs_fp32_cosine", "finite", "dims_varying"]:
        print(f"{k}: {r[k]}")
    print(
        "\n| 精度 | 批次 | 窗口/秒 | 顯存峰值（已配置） | 顯存峰值（保留） |\n|---|---|---|---|---|"
    )
    for run in r["runs"]:
        if "skipped" in run:
            print(f"| {run['precision']} | {run['batch']} | 沒跑：{run['skipped']} | | |")
        else:
            print(
                f"| {run['precision']} | {run['batch']} | {run['windows_per_s']} "
                f"| {run['peak_allocated_gib']} GiB | {run['peak_reserved_gib']} GiB |"
            )


if __name__ == "__main__":
    sys.exit(main())
