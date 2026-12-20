from __future__ import annotations

import torch

from src.splitfed.config import ExperimentConfig


def adaptable_num_bytes(state: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in state.values())


class CommunicationMeter:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.forward_bytes = 0
        self.backward_bytes = 0
        self.label_bytes = 0
        self.model_sync_bytes = 0
        self.defense_metadata_bytes = 0

    def _wire_bytes(self, tensor: torch.Tensor) -> int:
        return (
            tensor.numel()
            * self.config.communication.wire_bytes_per_element
        )

    def add_cut_tensor(self, tensor: torch.Tensor, backward: bool = True) -> None:
        payload_bytes = self._wire_bytes(tensor)
        self.forward_bytes += payload_bytes
        if backward:
            self.backward_bytes += payload_bytes

    def add_u_shape_exchange(
        self,
        client_hidden: torch.Tensor,
        server_hidden: torch.Tensor,
        client_head_backward: bool = True,
    ) -> None:
        """Count activation/gradient traffic across both U-shape cuts.

        Forward traffic consists of the head activation upload and server
        activation download. Backward always uploads the tail gradient; the
        server-to-head cut gradient exists only when the client head trains.
        Labels are intentionally absent from this interface.
        """
        client_payload = self._wire_bytes(client_hidden)
        server_payload = self._wire_bytes(server_hidden)
        self.forward_bytes += client_payload + server_payload
        self.backward_bytes += server_payload
        if client_head_backward:
            self.backward_bytes += client_payload

    def add_defense_metadata(self, scalar_count: int) -> None:
        if scalar_count <= 0:
            return
        self.defense_metadata_bytes += (
            scalar_count
            * self.config.communication.wire_bytes_per_element
        )

    def add_model_sync(
        self,
        state: dict[str, torch.Tensor],
        num_clients: int,
    ) -> None:
        if not self.config.communication.count_model_sync:
            return
        # One global broadcast and one local upload per selected client.
        self.model_sync_bytes += (
            adaptable_num_bytes(state)
            * num_clients
            * 2
        )

    @property
    def total_bytes(self) -> int:
        return (
            self.forward_bytes
            + self.backward_bytes
            + self.label_bytes
            + self.model_sync_bytes
            + self.defense_metadata_bytes
        )

    def as_dict(self) -> dict[str, float]:
        mib = 1024**2
        return {
            "comm_forward_MB": self.forward_bytes / mib,
            "comm_backward_MB": self.backward_bytes / mib,
            "comm_label_upload_MB": self.label_bytes / mib,
            "comm_model_sync_MB": self.model_sync_bytes / mib,
            "comm_defense_metadata_MB": (
                self.defense_metadata_bytes / mib
            ),
            "comm_total_MB": self.total_bytes / mib,
        }
