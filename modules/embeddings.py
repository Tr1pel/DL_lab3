from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def collate_fn(
    sequences: Sequence[Sequence[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Дополняет последовательности справа и строит маску по исходным длинам."""
    if not sequences:
        return torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.bool)

    tokens = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    attention_mask = torch.arange(input_ids.size(1)) < lengths.unsqueeze(1)
    return input_ids, attention_mask


class TokenEmbeddingPipeline(nn.Module):
    """Объединяет эмбеддинги токенов, синусоидальные позиции и нормализацию."""

    def __init__(
        self, vocab_size: int, d_model: int, max_len: int, dropout: float, pad_idx: int
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
        angles = positions * frequencies
        encoding = torch.empty(max_len, d_model)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, : d_model // 2].cos()
        self.register_buffer("position_encoding", encoding, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.position_encoding.size(0):
            raise ValueError(f"Длина последовательности {seq_len} превышает max_len")
        hidden = self.embedding(input_ids)
        positions = self.position_encoding[:seq_len].to(dtype=hidden.dtype)
        return self.dropout(self.norm(hidden + positions))
