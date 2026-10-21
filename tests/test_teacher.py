from types import SimpleNamespace

import torch

from canfl.teacher.moment import encode, encode_per_channel


class FakeMoment:
    """代替 MOMENT（CI 沒有權重）：回傳 [窗口, 通道, 64 個 patch, d_model] 的固定特徵。"""

    def __init__(self, d_model=4):
        self.d_model = d_model

    def embed(self, x_enc, reduction):
        assert reduction == "none"
        b, c, t = x_enc.shape
        assert t == 512
        # 第 p 個 patch 的特徵全是 p，每個通道一樣
        patch = torch.arange(t // 8, dtype=torch.float32)[None, None, :, None]
        return SimpleNamespace(embeddings=patch.expand(b, c, t // 8, self.d_model))


def test_encode_concatenates_all_patches_and_last_64_bins():
    out = encode(FakeMoment(), torch.zeros(3, 512, 29))
    assert out.shape == (3, 8)
    # 64 個 patch（0..63）的平均是 31.5；最後 8 個 patch（56..63）的平均是 59.5
    assert torch.allclose(out[:, :4], torch.full((3, 4), 31.5))
    assert torch.allclose(out[:, 4:], torch.full((3, 4), 59.5))


def test_encode_per_channel_keeps_channels_apart():
    out = encode_per_channel(FakeMoment(), torch.zeros(2, 512, 29))
    assert out.shape == (2, 29 * 4)
    assert torch.allclose(out, torch.full((2, 29 * 4), 59.5))
