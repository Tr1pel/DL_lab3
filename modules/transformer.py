from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from modules.embeddings import TokenEmbeddingPipeline


class TransformerBlock(nn.Module):
    """Блок self-attention и FFN с нормализацией перед каждым подслоем."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model должен делиться на положительное число голов")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attention_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attention_output = nn.Linear(d_model, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        hidden = hidden + self.dropout(self.attention_output(attended))
        return hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))


class TransformerEncoder(nn.Module):
    """Кодирует последовательность токенов с учётом маски паддинга."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int,
        dropout: float,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embeddings = TokenEmbeddingPipeline(vocab_size, d_model, max_len, dropout, pad_idx)
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Формы input_ids и attention_mask должны совпадать")

        key_mask = attention_mask.to(torch.bool)[:, None, None, :]
        hidden = self.embeddings(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, key_mask)
        return self.norm(hidden)
