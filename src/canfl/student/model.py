"""Shared Transformer with masked-message and scalar window heads."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 128
BYTE_PAD = 256
MAX_DLC = 8
MASK_RATIO = 0.15
SCORE_GROUPS = 8


class Windows(NamedTuple):
    ids: torch.Tensor
    payload: torch.Tensor
    dlc: torch.Tensor
    timing: torch.Tensor

    def take(self, index, device):
        return Windows(*(x[index].to(device, non_blocking=True) for x in self))


class Student(nn.Module):
    """One token per CAN frame, two shared encoder layers, two readouts."""

    def __init__(self, n_ids: int, *, width=64, layers=2):
        super().__init__()
        self.ids = nn.Embedding(n_ids + 1, 24)
        self.bytes = nn.Embedding(BYTE_PAD + 1, 8, padding_idx=BYTE_PAD)
        self.dlc = nn.Embedding(MAX_DLC + 1, 4)
        self.project = nn.Linear(24 + 8 * 8 + 4 + 2, width)
        self.position = nn.Parameter(torch.empty(WINDOW, width))
        self.masked_token = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.masked_token, std=0.02)
        block = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.10, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.score_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.id_head = nn.Linear(width, n_ids + 1)
        self.byte_features = nn.Linear(width, 8 * 16)
        self.byte_head = nn.Linear(16, BYTE_PAD)

    def features(self, x: Windows, mask: torch.Tensor | None = None) -> torch.Tensor:
        token = torch.cat(
            (self.ids(x.ids), self.bytes(x.payload).flatten(2), self.dlc(x.dlc), x.timing),
            dim=-1,
        )
        token = self.project(token)
        if mask is not None:
            token = torch.where(mask.unsqueeze(-1), self.masked_token, token)
        return self.encoder(token + self.position)

    def forward(self, x: Windows) -> torch.Tensor:
        return self.score_head(self.features(x).mean(dim=1)).squeeze(-1)

    def masked_nll(self, x: Windows, mask: torch.Tensor) -> torch.Tensor:
        """Mean negative log probability of the selected frame's ID and valid bytes."""
        hidden = self.features(x, mask)[mask]
        id_loss = F.cross_entropy(self.id_head(hidden), x.ids[mask], reduction="none")
        byte_logits = self.byte_head(self.byte_features(hidden).reshape(-1, MAX_DLC, 16))
        byte_loss = F.cross_entropy(
            byte_logits.flatten(0, 1),
            x.payload[mask].reshape(-1),
            ignore_index=BYTE_PAD,
            reduction="none",
        ).reshape(-1, MAX_DLC)
        return (id_loss + byte_loss.sum(dim=1)) / (1 + x.dlc[mask])

    @torch.inference_mode()
    def top5_nll(self, x: Windows) -> torch.Tensor:
        """Cover each frame once with eight interleaved mask groups."""
        positions = torch.arange(WINDOW, device=x.ids.device)
        scores = torch.empty_like(x.timing[..., 0])
        for group in range(SCORE_GROUPS):
            mask = (positions % SCORE_GROUPS == group).expand_as(x.ids)
            scores[mask] = self.masked_nll(x, mask)
        return scores.topk(5, dim=1).values.mean(dim=1)


class DenseStudent(Student):
    """Learn a scalar Teacher target for every unmasked frame."""

    def __init__(self, n_ids: int):
        super().__init__(n_ids)
        self.message_head = nn.Linear(64, 1)

    def message_scores(self, x: Windows) -> torch.Tensor:
        return self.message_head(self.features(x)).squeeze(-1)

    def forward(self, x: Windows) -> torch.Tensor:
        return self.message_scores(x).topk(5, dim=1).values.mean(dim=1)


def random_mask(count: int, rng: torch.Generator, device: torch.device) -> torch.Tensor:
    draw = torch.rand((count, WINDOW), generator=rng)
    selected = draw.topk(round(MASK_RATIO * WINDOW), dim=1).indices
    return torch.zeros_like(draw, dtype=torch.bool).scatter_(1, selected, True).to(device)
