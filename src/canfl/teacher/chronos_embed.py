"""S7b T9：用 Chronos（另一個時間序列基礎模型家族）抽特徵，跟 MOMENT 比。

Chronos 要新版 transformers，跟 momentfm 綁定的 4.33 不相容，所以這支程式在另一個環境
（主機一的 ~/envs/chronos，套件版本記在 docs/steps/S07b-teacher.md）裡跑，由 explore 的 t9 呼叫：

    PYTHONPATH=~/can-fl/src ~/envs/chronos/bin/python -m canfl.teacher.chronos_embed \\
        --model chronos-2 --starts 起點.npy --out 特徵.npz

canfl.data 只用到 numpy，在那個環境也能匯入。特徵的排法跟 moment.encode_both 一樣：
[通道平均的整個窗口、通道平均的最後 64 格、每個通道的最後 64 格]。Chronos 每 16 格一個 patch，
512 格是 32 個 patch，最後 64 格是最後 4 個；輸出裡 patch 後面的 [REG] 等特殊 token 不用。

- chronos-bolt-base：每個通道當成一條單變量序列，跟 MOMENT 的用法一樣。
- chronos-2：29 個通道當成同一條多變量序列一起送進去，通道之間會交換資訊（Chronos-2 的設計）。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from canfl.data.preprocess import DATA, load_processed
from canfl.data.split import TARGET_BINS, TEACHER_BINS

# 名稱：(Hugging Face 模型, 固定版本, 種類)
MODELS = {
    "chronos-bolt-base": (
        "amazon/chronos-bolt-base",
        "5d9f166d69f47aef3401367a7b842e78fe97b121",
        "bolt",
    ),
    "chronos-2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c", "chronos2"),
}
PATCH = 16
BATCH = 16


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--starts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processed", type=Path, default=DATA / "processed" / "car-hacking-10ms")
    args = ap.parse_args(argv)

    import torch
    from chronos import Chronos2Pipeline, ChronosBoltPipeline

    _, counts, _ = load_processed(args.processed)
    starts = np.load(args.starts)
    model_id, revision, kind = MODELS[args.model]
    cls = ChronosBoltPipeline if kind == "bolt" else Chronos2Pipeline
    pipe = cls.from_pretrained(model_id, revision=revision, device_map="cuda", dtype=torch.bfloat16)
    n_patches = TEACHER_BINS // PATCH
    last = TARGET_BINS // PATCH
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for k, i in enumerate(range(0, len(starts), BATCH)):
            idx = starts[i : i + BATCH, None] + np.arange(TEACHER_BINS)
            # [窗口, 通道, 512]
            x = torch.from_numpy(counts[idx].astype(np.float32)).transpose(1, 2)
            b, c, _ = x.shape
            if kind == "bolt":
                e, _ = pipe.embed(x.reshape(b * c, -1))
                e = e.reshape(b, c, e.shape[1], -1)
            else:
                emb, _ = pipe.embed(x, batch_size=b * c)
                e = torch.stack(list(emb))  # [窗口, 通道, token, d]
            e = e[:, :, :n_patches].float()
            per_patch = e.mean(dim=1)
            pooled = torch.cat([per_patch.mean(dim=1), per_patch[:, -last:].mean(dim=1)], dim=1)
            per_channel = e[:, :, -last:].mean(dim=2).flatten(start_dim=1)
            out.append(torch.cat([pooled, per_channel], dim=1).cpu())
            if k % 50 == 49:
                done, secs = i + len(idx), time.perf_counter() - t0
                print(f"  {done}/{len(starts)} 個窗口，{secs:.0f} 秒", flush=True)
    feats = torch.cat(out).numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        starts=starts,
        features=feats.astype(np.float16),
        d=e.shape[-1],
        model=model_id,
        revision=revision,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
