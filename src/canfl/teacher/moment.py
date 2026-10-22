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
# 其他大小（S7b T8），同一天發布的版本
SIZES = {
    "small": ("AutonLab/MOMENT-1-small", "411e288267f82cce86296dbe4d6c8bc533cc162f"),
    "base": ("AutonLab/MOMENT-1-base", "5e44b0ea26376a176360f87831124e018f876d96"),
    "large": (MODEL_ID, REVISION),
}
PATCH_LEN = 8  # MOMENT 每 8 格切成一個 patch，512 格是 64 個 patch
# 推論用 bf16、批次 16：速度跟批次 64 一樣，顯存約 3.2 GiB（S6、D19）
BATCH = 16


def load_moment(
    device: str = "cuda", size: str = "large", task: str = "embedding"
) -> torch.nn.Module:
    """task 是 "embedding"（只要表示）或 "reconstruction"（連預訓練的重建頭一起載入，
    S7b 的 T4、T5 用）。"""
    from momentfm import MOMENTPipeline

    model_id, revision = SIZES[size]
    model = MOMENTPipeline.from_pretrained(
        model_id, revision=revision, model_kwargs={"task_name": task}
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


@torch.no_grad()
def encode_per_channel(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """跟 encode 一樣，但不對通道平均：每個通道各取最後 64 格的特徵，回傳 [窗口, 通道 × d_model]。

    通道平均會讓「哪個 ID 的訊息數在變」的資訊消失，gear 和 RPM 就分不開（S7 第一輪）。
    """
    out = model.embed(x_enc=x.transpose(1, 2).float(), reduction="none").embeddings
    last = TARGET_BINS // PATCH_LEN
    return out[:, :, -last:].mean(dim=2).flatten(start_dim=1).float()


@torch.no_grad()
def encode_both(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """一次前向同時算 encode 和 encode_per_channel，接在一起回傳 [窗口, (2 + 通道) × d_model]。

    S7 分兩次算；S7b 換了模型（微調後、其他大小）要重算特徵，合在一起省一半時間。
    """
    out = model.embed(x_enc=x.transpose(1, 2).float(), reduction="none").embeddings
    last = TARGET_BINS // PATCH_LEN
    per_patch = out.mean(dim=1)
    pooled = torch.cat([per_patch.mean(dim=1), per_patch[:, -last:].mean(dim=1)], dim=1)
    return torch.cat([pooled, out[:, :, -last:].mean(dim=2).flatten(start_dim=1)], dim=1).float()


def encode_windows(
    model: torch.nn.Module, counts: np.ndarray, starts: np.ndarray, fn=encode
) -> np.ndarray:
    """把 counts[起點 : 起點 + 512] 這些窗口用 fn（encode 或 encode_per_channel）轉成特徵。"""
    out = []
    t0 = time.perf_counter()
    for k, i in enumerate(range(0, len(starts), BATCH)):
        idx = starts[i : i + BATCH, None] + np.arange(TEACHER_BINS)
        x = torch.from_numpy(counts[idx].astype(np.float32)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(fn(model, x).cpu())
        if k % 50 == 49:
            done = i + len(idx)
            print(f"  {done}/{len(starts)} 個窗口，{time.perf_counter() - t0:.0f} 秒", flush=True)
    return torch.cat(out).numpy()
