"""MOMENT 老師：載入預訓練的 MOMENT-1-large，把窗口轉成特徵。

本體不訓練，之後只在特徵上訓練分類頭（線性探測，S7）。
"""

import time

import numpy as np
import torch

from canfl.data.split import TARGET_BINS, TEACHER_BINS

MODEL_ID = "AutonLab/MOMENT-1-large"
# 固定版本（2025-03-26），Hugging Face 上的模型之後更新也不影響結果
REVISION = "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc"
PATCH_LEN = 8  # MOMENT 每 8 格切成一個 patch，512 格是 64 個 patch
# 推論用 bf16、批次 16：速度跟批次 64 一樣，顯存約 3.2 GiB（S6、D19）
BATCH = 16


def load_moment(device: str = "cuda") -> torch.nn.Module:
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_ID, revision=REVISION, model_kwargs={"task_name": "embedding"}
    )
    model.init()
    return model.to(device).eval()


@torch.no_grad()
def encode(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """x：[窗口, 512 格, 通道]，排列跟 counts 一樣。回傳 [窗口, 2 × d_model]。

    MOMENT 對每個通道各自編碼，這裡先對通道平均，再接起兩段特徵：
    所有 patch 的平均，和最後 64 格（8 個 patch）的平均，後者就是 D17 的標註範圍。
    """
    out = model.embed(x_enc=x.transpose(1, 2).float(), reduction="none").embeddings
    per_patch = out.mean(dim=1)  # [窗口, patch, d_model]
    last = TARGET_BINS // PATCH_LEN
    return torch.cat([per_patch.mean(dim=1), per_patch[:, -last:].mean(dim=1)], dim=1).float()


def encode_windows(model: torch.nn.Module, counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """把 counts[起點 : 起點 + 512] 這些窗口轉成特徵，回傳 [窗口, 2 × d_model]。"""
    out = []
    t0 = time.perf_counter()
    for k, i in enumerate(range(0, len(starts), BATCH)):
        idx = starts[i : i + BATCH, None] + np.arange(TEACHER_BINS)
        x = torch.from_numpy(counts[idx].astype(np.float32)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(encode(model, x).cpu())
        if k % 50 == 49:
            done = i + len(idx)
            print(f"  {done}/{len(starts)} 個窗口，{time.perf_counter() - t0:.0f} 秒", flush=True)
    return torch.cat(out).numpy()
