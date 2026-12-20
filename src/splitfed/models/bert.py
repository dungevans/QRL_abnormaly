from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BertEmbeddings(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_position_embeddings: int,
        type_vocab_size: int,
        dropout_prob: float,
    ):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            vocab_size,
            hidden_size,
            padding_idx=0,
        )
        self.position_embeddings = nn.Embedding(
            max_position_embeddings,
            hidden_size,
        )
        self.token_type_embeddings = nn.Embedding(
            type_vocab_size,
            hidden_size,
        )
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, input_ids, token_type_ids=None):
        sequence_length = input_ids.size(1)
        position_ids = torch.arange(
            sequence_length,
            dtype=torch.long,
            device=input_ids.device,
        )
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        embeddings = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(position_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        embeddings = self.LayerNorm(embeddings)
        return self.dropout(embeddings)


class BertSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout_prob: float,
    ):
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = hidden_size

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)

    def _transpose(self, tensor):
        shape = tensor.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        tensor = tensor.view(*shape)
        return tensor.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        query = self._transpose(self.query(hidden_states))
        key = self._transpose(self.key(hidden_states))
        value = self._transpose(self.value(hidden_states))

        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / math.sqrt(self.attention_head_size)
        probabilities = F.softmax(scores, dim=-1)
        probabilities = self.dropout(probabilities)

        context = torch.matmul(probabilities, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        return context.view(*context.size()[:-2], self.all_head_size)


class BertSelfOutput(nn.Module):
    def __init__(self, hidden_size: int, dropout_prob: float):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout_prob: float,
    ):
        super().__init__()
        self.self = BertSelfAttention(
            hidden_size,
            num_attention_heads,
            dropout_prob,
        )
        self.output = BertSelfOutput(hidden_size, dropout_prob)

    def forward(self, hidden_states):
        return self.output(self.self(hidden_states), hidden_states)


class BertIntermediate(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)
        self.activation = nn.GELU()

    def forward(self, hidden_states):
        return self.activation(self.dense(hidden_states))


class BertOutput(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout_prob: float,
    ):
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout_prob: float,
    ):
        super().__init__()
        self.attention = BertAttention(
            hidden_size,
            num_attention_heads,
            dropout_prob,
        )
        self.intermediate = BertIntermediate(hidden_size, intermediate_size)
        self.output = BertOutput(
            hidden_size,
            intermediate_size,
            dropout_prob,
        )

    def forward(self, hidden_states):
        attention_output = self.attention(hidden_states)
        intermediate_output = self.intermediate(attention_output)
        return self.output(intermediate_output, attention_output)


class BertPooler(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        return self.activation(self.dense(hidden_states[:, 0]))


class BERT(nn.Module):
    def __init__(
        self,
        vocab_size: int = 28996,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout_prob: float = 0.1,
        n_block: int = 12,
        num_labels: int = 4,
    ):
        super().__init__()
        self.embeddings = BertEmbeddings(
            vocab_size,
            hidden_size,
            max_position_embeddings,
            type_vocab_size,
            dropout_prob,
        )
        self.layers = nn.ModuleList(
            [
                BertLayer(
                    hidden_size,
                    num_attention_heads,
                    intermediate_size,
                    dropout_prob,
                )
                for _ in range(n_block)
            ]
        )
        self.pooler = BertPooler(hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, token_type_ids=None):
        hidden = self.embeddings(input_ids, token_type_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        pooled = self.pooler(hidden)
        return self.classifier(self.dropout(pooled))
