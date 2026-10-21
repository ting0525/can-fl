import numpy

import canfl
from canfl import envcheck


def test_package_imports():
    assert canfl.__version__


def test_numpy_is_1x():
    # momentfm 依賴的 transformers 4.33 不支援 numpy 2
    assert numpy.__version__.startswith("1.")


def test_envcheck_passes_without_requiring_gpu():
    # 會實際載入 torch、momentfm、flwr；CI 沒有 GPU，所以不加 --require-gpu
    assert envcheck.main([]) == 0
