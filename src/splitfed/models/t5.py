from __future__ import annotations

import copy

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration


class SplitT5Client(nn.Module):
    """U-shaped T5 client: input embedding plus private decoder/LM head."""

    def __init__(self, full_model: T5ForConditionalGeneration):
        super().__init__()
        self.config = full_model.config
        self.input_embeddings = copy.deepcopy(
            full_model.encoder.embed_tokens
        )
        self.decoder = full_model.decoder

        # Keep the projection private. It is deliberately not tied to the
        # input embedding so an optionally trainable LM head cannot mutate a
        # frozen embedding through shared storage.
        self.lm_head = copy.deepcopy(full_model.lm_head)

    def forward(self, input_ids, attention_mask=None):
        return self.forward_head(input_ids, attention_mask)

    def forward_head(self, input_ids, attention_mask=None):
        return self.input_embeddings(input_ids), attention_mask

    def _shift_right(self, labels: torch.Tensor) -> torch.Tensor:
        pad_token_id = self.config.pad_token_id
        decoder_start_token_id = self.config.decoder_start_token_id
        if pad_token_id is None or decoder_start_token_id is None:
            raise ValueError(
                "T5 requires pad_token_id and decoder_start_token_id."
            )

        shifted = labels.new_full(labels.shape, pad_token_id)
        shifted[..., 1:] = labels[..., :-1].clone()
        shifted[..., 0] = decoder_start_token_id
        shifted.masked_fill_(shifted == -100, pad_token_id)
        return shifted

    def forward_tail(
        self,
        encoder_hidden_states,
        encoder_attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        labels=None,
    ):
        if decoder_input_ids is None:
            if labels is None:
                raise ValueError(
                    "T5 client tail needs decoder_input_ids or labels."
                )
            decoder_input_ids = self._shift_right(labels)

        outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=True,
        )
        sequence_output = outputs.last_hidden_state
        if self.config.tie_word_embeddings:
            sequence_output = sequence_output * (
                self.config.d_model**-0.5
            )
        return self.lm_head(sequence_output)


class SplitT5Server(nn.Module):
    """Server-side T5 encoder operating only on client embeddings."""

    def __init__(self, full_model: T5ForConditionalGeneration):
        super().__init__()
        self.encoder = full_model.encoder
        # The server always receives inputs_embeds, so retaining the shared
        # token embedding here would waste memory and duplicate client data.
        self.encoder.embed_tokens = None

    def forward(
        self,
        hidden,
        attention_mask=None,
    ):
        outputs = self.encoder(
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return outputs.last_hidden_state
