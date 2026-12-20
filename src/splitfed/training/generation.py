"""Autoregressive generation using the live client/server T5 weights."""
from __future__ import annotations

import torch
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.modeling_t5 import T5PreTrainedModel


class SplitT5GenerationView(T5ForConditionalGeneration):
    """A non-owning HF generation view: no second copy of the model weights.

    The encoder output is computed through the split path before generate().
    The inherited T5 decoder uses exactly the live decoder and LoRA modules.
    """

    def __init__(self, client, server):
        T5PreTrainedModel.__init__(self, client.config)
        self.model_dim = client.config.d_model
        self.shared = client.input_embeddings
        self.encoder = server.encoder
        self.decoder = client.decoder
        self.lm_head = client.lm_head
        self.model_parallel = False
        self.device_map = None


@torch.no_grad()
def generate_t5_responses(client, server, input_ids, attention_mask, *, max_new_tokens: int, num_beams: int):
    client_training, server_training = client.training, server.training
    try:
        client.eval()
        server.eval()
        hidden, mask = client.forward_head(input_ids, attention_mask)
        encoded = server(hidden, mask)
        view = SplitT5GenerationView(client, server)
        return view.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=encoded),
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            length_penalty=1.0,
            **({"early_stopping": True} if num_beams > 1 else {}),
        )
    finally:
        client.train(client_training)
        server.train(server_training)
