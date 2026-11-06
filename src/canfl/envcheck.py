"""檢查執行環境：套件版本、GPU、MOMENT 和 Flower 能不能載入。

用法：uv run python -m canfl.envcheck [--require-gpu]
"""

import argparse
import platform
import sys
from importlib.metadata import PackageNotFoundError, version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-gpu", action="store_true", help="沒有 CUDA GPU 就回傳失敗")
    args = parser.parse_args(argv)

    import numpy
    import torch

    print(f"python      {platform.python_version()}")
    print(f"numpy       {numpy.__version__}")
    print(f"torch       {torch.__version__} (cuda build {torch.version.cuda})")
    print(f"transformers {version('transformers')}")
    print(f"flwr        {version('flwr')}")

    # 只確認載得進來，不下載權重。poc 組和 teacher 組互斥（D35），看裝的是哪一組
    import flwr  # noqa: F401

    try:
        print(f"momentfm    {version('momentfm')}（poc 組）")
        from momentfm import MOMENTPipeline  # noqa: F401
    except PackageNotFoundError:
        from transformers import ModernBertForMaskedLM  # noqa: F401

        print("ModernBERT  可以載入（teacher 組）")

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        x = torch.randn(1024, 1024, device="cuda")
        ok = torch.allclose((x @ x).cpu(), x.cpu() @ x.cpu(), atol=1e-2)
        print(f"gpu         {name}, sm_{cap[0]}{cap[1]}, {mem:.1f} GiB, matmul ok={ok}")
        if not ok:
            return 1
    else:
        print("gpu         none")
        if args.require_gpu:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
