from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers.activations import NewGELUActivation
from transformers.pytorch_utils import Conv1D


class Attention(nn.Module):
    def __init__(self, embed_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if embed_size % num_heads != 0:
            raise ValueError("embed_size must be divisible by num_heads.")
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        self.c_attn = Conv1D(3 * embed_size, embed_size)
        self.c_proj = Conv1D(embed_size, embed_size)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, hidden, mask=None):
        batch, tokens, embedding = hidden.shape
        qkv = self.c_attn(hidden)
        query, key, value = qkv.split(embedding, dim=-1)

        query = query.view(batch, tokens, self.num_heads, self.head_dim)
        key = key.view(batch, tokens, self.num_heads, self.head_dim)
        value = value.view(batch, tokens, self.num_heads, self.head_dim)

        attention = torch.einsum(
            "bqhd,bkhd->bhqk",
            query,
            key,
        ) / math.sqrt(self.head_dim)
        if mask is not None:
            attention = attention.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(attention, dim=-1)
        attention = self.attn_drop(attention)

        output = torch.einsum(
            "bhqk,bkhd->bqhd",
            attention,
            value,
        )
        output = output.contiguous().view(batch, tokens, embedding)
        return self.resid_drop(self.c_proj(output))


class MLP(nn.Module):
    def __init__(self, embed_size: int, dropout: float):
        super().__init__()
        self.c_fc = Conv1D(4 * embed_size, embed_size)
        self.c_proj = Conv1D(embed_size, 4 * embed_size)
        self.dropout = nn.Dropout(dropout)
        self.activation = NewGELUActivation()

    def forward(self, hidden):
        hidden = self.c_fc(hidden)
        hidden = self.activation(hidden)
        hidden = self.c_proj(hidden)
        return self.dropout(hidden)


class GPT2Block(nn.Module):
    def __init__(self, embed_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_size)
        self.attn = Attention(embed_size, num_heads, dropout)
        self.ln_2 = nn.LayerNorm(embed_size)
        self.mlp = MLP(embed_size, dropout)

    def forward(self, hidden, mask):
        hidden = hidden + self.attn(self.ln_1(hidden), mask=mask)
        hidden = hidden + self.mlp(self.ln_2(hidden))
        return hidden


def build_causal_mask(batch: int, tokens: int, device):
    return (
        torch.ones(tokens, tokens, device=device)
        .tril()
        .unsqueeze(0)
        .unsqueeze(1)
        .expand(batch, 1, tokens, tokens)
    )


class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50257,
        max_length: int = 1024,
        n_layer: int = 12,
        n_head: int = 12,
        n_embd: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(max_length, n_embd)
        self.drop = nn.Dropout(dropout)
        self.h = nn.ModuleList(
            [GPT2Block(n_embd, n_head, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        batch, tokens = input_ids.shape
        hidden = self.wte(input_ids)
        positions = torch.arange(
            0,
            tokens,
            device=input_ids.device,
        ).unsqueeze(0)
        hidden = self.drop(hidden + self.wpe(positions))

        mask = build_causal_mask(batch, tokens, input_ids.device)
        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :].to(mask.dtype)
            query_mask = attention_mask[:, None, :, None].to(mask.dtype)
            mask = mask * key_mask * query_mask

        for block in self.h:
            hidden = block(hidden, mask)
        return self.lm_head(self.ln_f(hidden)), mask
