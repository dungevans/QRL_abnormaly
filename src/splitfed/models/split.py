from __future__ import annotations

import copy

import torch
import torch.nn as nn

from src.splitfed.models.bert import BERT
from src.splitfed.models.gpt2 import GPT2, build_causal_mask


class SplitBERTClient(nn.Module):
    """U-shaped BERT client containing both the head and private tail."""

    def __init__(
        self,
        full_model: BERT,
        cut_layer: int,
        tail_layers: int,
    ):
        super().__init__()
        self.embeddings = copy.deepcopy(full_model.embeddings)
        self.head_layers = nn.ModuleList(
            copy.deepcopy(list(full_model.layers[:cut_layer]))
        )
        self.tail_layers = nn.ModuleList(
            copy.deepcopy(list(full_model.layers[-tail_layers:]))
        )
        self.pooler = copy.deepcopy(full_model.pooler)
        self.dropout = copy.deepcopy(full_model.dropout)
        self.classifier = copy.deepcopy(full_model.classifier)

    def forward(self, input_ids, attention_mask=None):
        return self.forward_head(input_ids, attention_mask)

    def forward_head(self, input_ids, attention_mask=None):
        del attention_mask
        hidden = self.embeddings(input_ids)
        for layer in self.head_layers:
            hidden = layer(hidden)
        return hidden

    def forward_tail(self, hidden, attention_mask=None):
        del attention_mask
        for layer in self.tail_layers:
            hidden = layer(hidden)
        pooled = self.pooler(hidden)
        return self.classifier(self.dropout(pooled))


class SplitBERTServer(nn.Module):
    """BERT middle blocks. It never receives labels or produces logits."""

    def __init__(
        self,
        full_model: BERT,
        cut_layer: int,
        tail_layers: int,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            copy.deepcopy(
                list(full_model.layers[cut_layer:-tail_layers])
            )
        )

    def forward(self, hidden, attention_mask=None):
        del attention_mask
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


class SplitGPT2Client(nn.Module):
    """U-shaped GPT-2 client containing the embedding/head and LM tail."""

    def __init__(
        self,
        full_model: GPT2,
        cut_layer: int,
        tail_layers: int,
    ):
        super().__init__()
        self.wte = copy.deepcopy(full_model.wte)
        self.wpe = copy.deepcopy(full_model.wpe)
        self.drop = copy.deepcopy(full_model.drop)
        self.head_blocks = nn.ModuleList(
            copy.deepcopy(list(full_model.h[:cut_layer]))
        )
        self.tail_blocks = nn.ModuleList(
            copy.deepcopy(list(full_model.h[-tail_layers:]))
        )
        self.ln_f = copy.deepcopy(full_model.ln_f)
        self.lm_head = copy.deepcopy(full_model.lm_head)

    def forward(self, input_ids, attention_mask=None):
        return self.forward_head(input_ids, attention_mask)

    def forward_head(self, input_ids, attention_mask=None):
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

        for block in self.head_blocks:
            hidden = block(hidden, mask)
        return hidden, mask

    def forward_tail(self, hidden, attention_mask=None):
        for block in self.tail_blocks:
            hidden = block(hidden, attention_mask)
        return self.lm_head(self.ln_f(hidden))


class SplitGPT2Server(nn.Module):
    """GPT-2 middle blocks. Labels and the LM head remain on the client."""

    def __init__(
        self,
        full_model: GPT2,
        cut_layer: int,
        tail_layers: int,
    ):
        super().__init__()
        self.h = nn.ModuleList(
            copy.deepcopy(
                list(full_model.h[cut_layer:-tail_layers])
            )
        )

    def forward(self, hidden, attention_mask=None):
        for block in self.h:
            hidden = block(hidden, attention_mask)
        return hidden
