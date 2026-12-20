from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ScheduledMicroBatch:
    client_id: int
    microbatch_index: int
    payload: Any
    forward_order: int
    server_order: int = 0
    backward_order: int = 0
    forward_event: int = 0
    server_event: int = 0
    backward_event: int = 0


class OneForwardOneBackwardScheduler:
    """Bounded event scheduler for virtual parallel SplitFed clients.

    The scheduler allows at most one in-flight micro-batch per client. After
    warm-up fills the forward queue, steady state completes one backward and
    admits one new forward, producing a logical 1F1B stream without requiring
    one full model replica per virtual client.
    """

    def __init__(self, client_ids: list[int], pipeline_depth: int):
        if pipeline_depth <= 0:
            raise ValueError("pipeline_depth must be positive.")
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("client_ids must be unique within a round.")
        self.pipeline_depth = min(pipeline_depth, max(len(client_ids), 1))
        self._ready = deque(int(client_id) for client_id in client_ids)
        self._inflight: set[int] = set()
        self._forward_queue: deque[ScheduledMicroBatch] = deque()
        self._backward_queue: deque[ScheduledMicroBatch] = deque()
        self._forward_count = 0
        self._server_count = 0
        self._backward_count = 0
        self._event_count = 0
        self.max_inflight = 0
        self.trace: list[dict[str, int | str]] = []

    @property
    def has_work(self) -> bool:
        return bool(
            self._ready
            or self._inflight
            or self._forward_queue
            or self._backward_queue
        )

    def _fill_forward_queue(
        self,
        issue_forward: Callable[[int], tuple[int, Any] | None],
    ) -> None:
        attempts = len(self._ready)
        while (
            self._ready
            and len(self._inflight) < self.pipeline_depth
            and attempts > 0
        ):
            attempts -= 1
            client_id = self._ready.popleft()
            if client_id in self._inflight:
                raise RuntimeError(
                    f"Client {client_id} already has an in-flight micro-batch."
                )
            issued = issue_forward(client_id)
            if issued is None:
                continue
            microbatch_index, payload = issued
            self._forward_count += 1
            self._event_count += 1
            item = ScheduledMicroBatch(
                client_id=client_id,
                microbatch_index=int(microbatch_index),
                payload=payload,
                forward_order=self._forward_count,
                forward_event=self._event_count,
            )
            self._inflight.add(client_id)
            self._forward_queue.append(item)
            self.max_inflight = max(self.max_inflight, len(self._inflight))

    def run(
        self,
        issue_forward: Callable[[int], tuple[int, Any] | None],
        server_forward: Callable[[ScheduledMicroBatch], None],
        client_backward: Callable[[ScheduledMicroBatch], bool],
    ) -> None:
        self._fill_forward_queue(issue_forward)
        while self.has_work:
            if not self._forward_queue:
                self._fill_forward_queue(issue_forward)
                if not self._forward_queue:
                    if self._inflight or self._backward_queue:
                        raise RuntimeError("1F1B scheduler reached an invalid state.")
                    break

            item = self._forward_queue.popleft()
            self._server_count += 1
            self._event_count += 1
            item.server_order = self._server_count
            item.server_event = self._event_count
            server_forward(item)
            self._backward_queue.append(item)

            backward_item = self._backward_queue.popleft()
            self._backward_count += 1
            self._event_count += 1
            backward_item.backward_order = self._backward_count
            backward_item.backward_event = self._event_count
            continue_client = bool(client_backward(backward_item))
            self._inflight.remove(backward_item.client_id)
            if continue_client:
                self._ready.append(backward_item.client_id)
            self.trace.append(
                {
                    "client_id": backward_item.client_id,
                    "microbatch_index": backward_item.microbatch_index,
                    "forward_order": backward_item.forward_order,
                    "server_order": backward_item.server_order,
                    "backward_order": backward_item.backward_order,
                    "forward_event": backward_item.forward_event,
                    "server_event": backward_item.server_event,
                    "backward_event": backward_item.backward_event,
                    "schedule": "parallel_1f1b",
                }
            )
            self._fill_forward_queue(issue_forward)

        if self._forward_count != self._backward_count:
            raise RuntimeError(
                "Every scheduled forward must have exactly one completion."
            )

    def diagnostics(self) -> dict[str, float | str]:
        server_clients = [int(row["client_id"]) for row in self.trace]
        switches = sum(
            current != previous
            for previous, current in zip(server_clients, server_clients[1:])
        )
        return {
            "pipeline_schedule": "parallel_1f1b",
            "pipeline_microbatch_count": float(len(self.trace)),
            "pipeline_max_inflight": float(self.max_inflight),
            "pipeline_client_switch_count": float(switches),
            "pipeline_client_switch_ratio": (
                switches / max(len(server_clients) - 1, 1)
            ),
            "pipeline_unique_clients": float(len(set(server_clients))),
        }
