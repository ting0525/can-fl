import numpy

import canfl
from canfl import envcheck


def test_package_imports():
    assert canfl.__version__


def test_numpy_is_1x():
    # 專案鎖 numpy 1.x（poc 組的 momentfm 不支援 numpy 2）
    assert numpy.__version__.startswith("1.")


def test_torch_comes_from_pytorch_index():
    # PyTorch 自己的索引，版本號會帶 +cpu 或 +cu128；沒有的話就是被同步成 PyPI 的 torch 了
    import torch

    assert "+" in torch.__version__


def test_envcheck_passes_without_requiring_gpu():
    # 會實際載入 torch、flwr，和 momentfm 或 ModernBERT（看裝哪一組）；
    # CI 沒有 GPU，所以不加 --require-gpu
    assert envcheck.main([]) == 0
