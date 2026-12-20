from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.splitfed.config import (
    HYBRID_Q_NETWORKS,
    QUANTUM_NETWORKS,
    QuantumQConfig,
    RecurrentDQNConfig,
)


@dataclass(frozen=True)
class Transition:
    state_sequence: np.ndarray
    action: int
    reward: float
    next_sequence: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self._items: deque[Transition] = deque(maxlen=capacity)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._items)

    def append(self, transition: Transition) -> None:
        self._items.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        indices = self._rng.choice(
            len(self._items),
            size=batch_size,
            replace=False,
        )
        items = list(self._items)
        return [items[int(index)] for index in indices]

    def state_dict(self) -> dict:
        return {
            "capacity": self._items.maxlen,
            "items": [
                {
                    "state_sequence": item.state_sequence.copy(),
                    "action": item.action,
                    "reward": item.reward,
                    "next_sequence": item.next_sequence.copy(),
                    "done": item.done,
                }
                for item in self._items
            ],
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        self._items.clear()
        for item in state.get("items", []):
            self.append(
                Transition(
                    state_sequence=np.asarray(
                        item["state_sequence"], dtype=np.float32
                    ).copy(),
                    action=int(item["action"]),
                    reward=float(item["reward"]),
                    next_sequence=np.asarray(
                        item["next_sequence"], dtype=np.float32
                    ).copy(),
                    done=bool(item.get("done", False)),
                )
            )
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay (Schaul et al., 2016)."""

    def __init__(
        self,
        capacity: int,
        seed: int,
        alpha: float = 0.4,
        epsilon: float = 1e-3,
    ):
        self._items: deque[Transition] = deque(maxlen=capacity)
        self._priorities: deque[float] = deque(maxlen=capacity)
        self._rng = np.random.default_rng(seed)
        self._alpha = float(alpha)
        self._epsilon = float(epsilon)
        self._max_priority = 1.0

    def __len__(self) -> int:
        return len(self._items)

    def append(self, transition: Transition) -> None:
        self._items.append(transition)
        self._priorities.append(self._max_priority)

    def sample(
        self,
        batch_size: int,
        beta: float = 0.4,
    ) -> tuple[list[Transition], np.ndarray, np.ndarray]:
        n = len(self._items)
        priorities = np.asarray(self._priorities, dtype=np.float64)
        scaled = np.power(np.maximum(priorities, self._epsilon), self._alpha)
        total = float(scaled.sum())
        if not math.isfinite(total) or total <= 0.0:
            probs = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            probs = scaled / total

        indices = self._rng.choice(n, size=batch_size, replace=False, p=probs)
        sampled_probs = np.maximum(probs[indices], 1e-12)
        weights = np.power(n * sampled_probs, -float(beta))
        max_weight = float(weights.max()) if weights.size else 1.0
        weights = (weights / max(max_weight, 1e-12)).astype(np.float32)

        items = list(self._items)
        batch = [items[int(idx)] for idx in indices]
        return batch, indices.astype(np.int64), weights

    def update_priorities(
        self,
        indices: np.ndarray,
        td_errors: np.ndarray,
    ) -> None:
        for idx, err in zip(indices, td_errors):
            value = abs(float(err))
            priority = (value if math.isfinite(value) else 1.0) + self._epsilon
            self._priorities[int(idx)] = priority
            if priority > self._max_priority:
                self._max_priority = priority

    def state_dict(self) -> dict:
        return {
            "capacity": self._items.maxlen,
            "items": [
                {
                    "state_sequence": item.state_sequence.copy(),
                    "action": item.action,
                    "reward": item.reward,
                    "next_sequence": item.next_sequence.copy(),
                    "done": item.done,
                }
                for item in self._items
            ],
            "priorities": [float(p) for p in self._priorities],
            "max_priority": float(self._max_priority),
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        self._items.clear()
        self._priorities.clear()
        items = state.get("items", [])
        saved_priorities = state.get("priorities")
        if saved_priorities is None or len(saved_priorities) != len(items):
            saved_priorities = [1.0] * len(items)
        for item, priority in zip(items, saved_priorities):
            self._items.append(
                Transition(
                    state_sequence=np.asarray(
                        item["state_sequence"], dtype=np.float32
                    ).copy(),
                    action=int(item["action"]),
                    reward=float(item["reward"]),
                    next_sequence=np.asarray(
                        item["next_sequence"], dtype=np.float32
                    ).copy(),
                    done=bool(item.get("done", False)),
                )
            )
            p_val = max(float(priority), self._epsilon)
            self._priorities.append(p_val)
        if self._priorities:
            self._max_priority = max(
                float(state.get("max_priority", 1.0)),
                max(self._priorities),
            )
        else:
            self._max_priority = 1.0
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]


class _GRUEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
        )

    def _encode_history(self, sequence: torch.Tensor) -> torch.Tensor:
        normalized = self.input_norm(sequence)
        output, _ = self.gru(normalized)
        return output[:, -1, :]


class RecurrentQNetwork(_GRUEncoder):
    def __init__(self, input_size: int, hidden_size: int, action_count: int):
        super().__init__(input_size, hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.head(self._encode_history(sequence))


def _resolve_quantum_backend(
    qml,
    requested_backend: str,
    n_qubits: int,
    torch_device: torch.device,
    shots: int | None = None,
):
    use_set_shots = hasattr(qml, "set_shots")
    dev_kwargs = {} if use_set_shots else {"shots": shots}
    if requested_backend == "auto":
        if torch_device.type == "cuda" and shots is None:
            try:
                dev = qml.device("lightning.gpu", wires=n_qubits, **dev_kwargs)
                return "lightning.gpu", dev
            except Exception:
                pass
        return "default.qubit", qml.device("default.qubit", wires=n_qubits, **dev_kwargs)

    try:
        dev = qml.device(requested_backend, wires=n_qubits, **dev_kwargs)
        return requested_backend, dev
    except Exception as exc:
        raise RuntimeError(
            f"Unable to initialize quantum backend={requested_backend!r}. "
            "For lightning.gpu install pennylane-lightning-gpu, cuQuantum, and a "
            "compatible NVIDIA driver, or use backend='auto'/'default.qubit'."
        ) from exc


def _split_feature_indices(
    input_size: int,
    syndrome_indices: tuple[int, ...],
    use_syndrome_split: bool,
) -> tuple[list[int], list[int]]:
    if not use_syndrome_split or not syndrome_indices:
        return list(range(input_size)), []
    valid_synd = sorted(
        {idx for idx in syndrome_indices if 0 <= idx < input_size}
    )
    if not valid_synd or len(valid_synd) >= input_size:
        return list(range(input_size)), []
    synd_set = set(valid_synd)
    cont = [i for i in range(input_size) if i not in synd_set]
    return cont, valid_synd


class _BaseSyndromeRecurrentQNetwork(nn.Module):
    """Shared classical temporal + syndrome-split encoder for Quantum & Bottleneck nets."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        action_count: int,
        quantum: QuantumQConfig,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__()
        self.quantum_config = quantum
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.action_count = action_count
        self.syndrome_indices = tuple(syndrome_indices)

        # Keep top-level `input_norm` for controller.py checkpoint shape inference.
        self.input_norm = nn.LayerNorm(input_size)

        cont_idx, synd_idx = _split_feature_indices(
            input_size,
            self.syndrome_indices,
            quantum.use_syndrome_split,
        )
        self._has_syndrome_split = len(synd_idx) > 0
        self.register_buffer("_cont_idx", torch.tensor(cont_idx, dtype=torch.long))
        self.register_buffer("_synd_idx", torch.tensor(synd_idx, dtype=torch.long))

        rnn_in_dim = len(cont_idx)
        dropout = quantum.lstm_dropout if quantum.lstm_layers > 1 else 0.0
        if quantum.recurrent_type == "gru":
            self.rnn: nn.Module = nn.GRU(
                input_size=rnn_in_dim,
                hidden_size=hidden_size,
                num_layers=quantum.lstm_layers,
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.rnn = nn.LSTM(
                input_size=rnn_in_dim,
                hidden_size=hidden_size,
                num_layers=quantum.lstm_layers,
                dropout=dropout,
                batch_first=True,
            )
        self.hidden_norm: nn.Module = (
            nn.LayerNorm(hidden_size) if quantum.use_hidden_norm else nn.Identity()
        )
        self.feature_reduction = nn.Linear(hidden_size, quantum.n_qubits)

        if self._has_syndrome_split:
            self.syndrome_embed: nn.Module | None = nn.Sequential(
                nn.Linear(len(synd_idx), quantum.syndrome_embed_dim),
                nn.SiLU(),
            )
            self._syndrome_out_dim = quantum.syndrome_embed_dim
        else:
            self.syndrome_embed = None
            self._syndrome_out_dim = 0

    def _encode_sequence(
        self,
        sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if sequence.ndim != 3:
            raise ValueError("Q-network input must be (batch, time, features).")
        normalized = self.input_norm(sequence)
        if self._has_syndrome_split:
            cont_seq = normalized.index_select(2, self._cont_idx)
            synd_vec = normalized[:, -1, :].index_select(1, self._synd_idx)
            assert self.syndrome_embed is not None
            synd_emb: torch.Tensor | None = self.syndrome_embed(synd_vec)
        else:
            cont_seq = normalized
            synd_emb = None

        output, _ = self.rnn(cont_seq)
        hidden = self.hidden_norm(output[:, -1, :])
        compressed = self.quantum_config.angle_scale * torch.tanh(
            self.feature_reduction(hidden)
        )
        return hidden, compressed, synd_emb

    def _build_head(self, core_out_dim: int, hidden_size: int, action_count: int, quantum: QuantumQConfig) -> None:
        if quantum.use_residual:
            res_dim = max(hidden_size // 2, 16)
            self.residual_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_size, res_dim),
                nn.LayerNorm(res_dim),
                nn.SiLU(),
            )
            self.residual_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            res_dim = 0
            self.residual_proj = None
            self.residual_gate = None

        head_in_dim = core_out_dim + self._syndrome_out_dim + res_dim
        if quantum.use_dueling:
            self.value_head: nn.Module | None = nn.Sequential(
                nn.Linear(head_in_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, 1),
            )
            self.advantage_head: nn.Module | None = nn.Sequential(
                nn.Linear(head_in_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, action_count),
            )
            self.head: nn.Module | None = None
        else:
            self.value_head = None
            self.advantage_head = None
            self.head = nn.Sequential(
                nn.Linear(head_in_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, action_count),
            )

    def _apply_head(
        self,
        core_features: torch.Tensor,
        hidden: torch.Tensor,
        synd_emb: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = [core_features]
        if synd_emb is not None:
            parts.append(synd_emb)
        if self.residual_proj is not None and self.residual_gate is not None:
            gate = torch.sigmoid(self.residual_gate)
            parts.append(gate * self.residual_proj(hidden))
        fused = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        if self.value_head is not None and self.advantage_head is not None:
            value = self.value_head(fused)
            advantage = self.advantage_head(fused)
            return value + (advantage - advantage.mean(dim=-1, keepdim=True))
        assert self.head is not None
        return self.head(fused)


class _QuantumCircuit:
    """Shared PennyLane circuit. Tensor ownership stays with the calling module."""

    def __init__(
        self,
        quantum: QuantumQConfig,
        torch_device: torch.device | None,
        *,
        trainable: bool,
        direct_q: bool = False,
    ):
        try:
            import pennylane as qml
        except ImportError as exc:
            raise ImportError(
                "Quantum networks require PennyLane. Install `pip install pennylane`."
            ) from exc

        device_hint = torch_device or torch.device("cpu")
        resolved_backend, q_device = _resolve_quantum_backend(
            qml,
            quantum.backend,
            quantum.n_qubits,
            device_hint,
            shots=quantum.shots,
        )
        if not trainable:
            resolved_diff_method = None
        elif quantum.diff_method == "auto":
            resolved_diff_method = (
                "adjoint" if resolved_backend.startswith("lightning.") else "backprop"
            )
        else:
            resolved_diff_method = quantum.diff_method

        self.quantum_backend = resolved_backend
        self.quantum_diff_method = resolved_diff_method
        self._quantum_on_cpu = resolved_backend != "lightning.gpu"
        self._use_broadcast = bool(
            resolved_backend == "default.qubit"
            and resolved_diff_method in (None, "backprop")
            and quantum.batch_mode == "broadcast"
            and quantum.shots is None
        )

        n_qubits = quantum.n_qubits
        n_layers = quantum.n_layers
        wires = tuple(range(n_qubits))
        rotation = quantum.embedding_rotation
        imprimitive = {"CNOT": qml.CNOT, "CZ": qml.CZ}[quantum.entangling_gate]
        if quantum.entanglement_ranges:
            strides = tuple(quantum.entanglement_ranges)
        else:
            strides = tuple((layer % max(n_qubits - 1, 1)) + 1 for layer in range(n_layers))

        data_reuploading = bool(quantum.data_reuploading)
        use_x = bool(quantum.use_x_observables)
        use_zz = bool(quantum.use_zz_observables)
        p_noise = float(quantum.depolarizing_noise)
        apply_noise = p_noise > 0.0 and resolved_backend == "default.mixed"

        def action_readout(inputs, weights, input_scales):
            # Skolik et al., Fig. 1 and Eqs. (10)–(12). The final RZ and CZ
            # commute with every Z readout, so omit them and their idle angles.
            for layer in range(n_layers):
                if data_reuploading or layer == 0:
                    angles = torch.atan(inputs * input_scales[layer])
                    qml.AngleEmbedding(angles, wires=wires, rotation=rotation)
                for w in wires:
                    qml.RY(weights[2 * layer, w], wires=w)
                if layer < n_layers - 1:
                    for w in wires:
                        qml.RZ(weights[2 * layer + 1, w], wires=w)
                    # A CZ is symmetric. A two-wire ring has only one edge.
                    for w in range(n_qubits // 2 if strides[layer] * 2 == n_qubits else n_qubits):
                        qml.CZ(wires=[w, (w + strides[layer]) % n_qubits])
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        def feature_readout(inputs, weights, input_scales):
            for layer in range(n_layers):
                if data_reuploading or layer == 0:
                    scale_row = input_scales[layer if data_reuploading else 0]
                    qml.AngleEmbedding(inputs * scale_row, wires=wires, rotation=rotation)
                for w in wires:
                    qml.RY(weights[layer, w, 0], wires=w)
                    qml.RZ(weights[layer, w, 1], wires=w)
                    if apply_noise:
                        qml.DepolarizingChannel(p_noise, wires=w)
                stride = strides[layer]
                for w in wires:
                    target_w = (w + stride) % n_qubits
                    imprimitive(wires=[w, target_w])
                    if apply_noise:
                        qml.DepolarizingChannel(p_noise, wires=target_w)
            for w in wires:
                qml.RY(weights[n_layers, w, 0], wires=w)
                qml.RZ(weights[n_layers, w, 1], wires=w)

            observables = []
            if use_x:
                observables.extend(qml.expval(qml.PauliX(w)) for w in wires)
            observables.extend(qml.expval(qml.PauliZ(w)) for w in wires)
            if use_zz:
                observables.extend(
                    qml.expval(qml.PauliZ(w) @ qml.PauliZ((w + 1) % n_qubits))
                    for w in wires
                )
            return observables

        circuit = qml.QNode(
            action_readout if direct_q else feature_readout,
            q_device, interface="torch", diff_method=resolved_diff_method,
        )
        if quantum.shots is not None and hasattr(qml, "set_shots"):
            circuit = qml.set_shots(circuit, quantum.shots)

        self._circuit = circuit
        # Match the order of the returned expectation values exactly.
        self.feature_names = (
            tuple(f"x_{w}" for w in wires if use_x)
            + tuple(f"z_{w}" for w in wires)
            + tuple(f"zz_{w}_{(w + 1) % n_qubits}" for w in wires if use_zz)
        )
        self.n_observables = len(self.feature_names)

    def __call__(
        self,
        compressed: torch.Tensor,
        weights: torch.Tensor,
        input_scales: torch.Tensor,
    ) -> torch.Tensor:
        if self._quantum_on_cpu:
            q_in = compressed.to(device="cpu", dtype=torch.float32)
            q_w = weights.to(device="cpu", dtype=torch.float32)
            q_s = input_scales.to(device="cpu", dtype=torch.float32)
        else:
            q_in = compressed
            q_w = weights
            q_s = input_scales

        if self._use_broadcast:
            q_features = torch.stack(self._circuit(q_in, q_w, q_s), dim=-1)
        else:
            q_features = torch.stack(
                [torch.stack(self._circuit(q_in[i], q_w, q_s)) for i in range(q_in.shape[0])],
                dim=0,
            )

        if not self._quantum_on_cpu and compressed.is_cuda and not q_features.is_cuda:
            raise RuntimeError(
                "Quantum output is not on CUDA when using lightning.gpu. "
                "Refusing a silent CUDA->CPU fallback."
            )
        q_features = q_features.to(device=compressed.device, dtype=compressed.dtype)
        expected_shape = (compressed.shape[0], self.n_observables)
        if q_features.shape != expected_shape:
            raise RuntimeError(
                f"Quantum feature shape mismatch: {tuple(q_features.shape)} != {expected_shape}"
            )
        return q_features


class GRUQuantumQNetwork(_GRUEncoder):
    """Skolik, Jerbi & Dunjko (2022), Eqs. 10–12, with a GRU state encoder."""

    def __init__(
        self, input_size: int, hidden_size: int, action_count: int,
        quantum: QuantumQConfig, torch_device: torch.device | None = None,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__(input_size, hidden_size)
        if (quantum.n_qubits != action_count or quantum.use_x_observables
                or quantum.use_zz_observables):
            raise ValueError("gru_quantum_q needs one Z observable per action.")
        self.quantum_config = quantum
        self.projection = nn.Linear(hidden_size, action_count)
        self.circuit = _QuantumCircuit(quantum, torch_device, trainable=True, direct_q=True)
        self.q_weights = nn.Parameter(torch.empty(2 * quantum.n_layers - 1, action_count))
        nn.init.uniform_(self.q_weights, quantum.init_low, quantum.init_high)
        scales = quantum.n_layers if quantum.data_reuploading else 1
        self.q_input_scales = nn.Parameter(torch.ones(scales, action_count))
        self.q_output_scales = nn.Parameter(torch.ones(action_count))

    def parameter_groups(self, base_lr: float) -> list[dict]:
        q = self.quantum_config
        return [
            {"params": [*self.input_norm.parameters(), *self.gru.parameters(),
                        *self.projection.parameters()], "lr": base_lr},
            {"params": [self.q_weights, self.q_input_scales],
             "lr": base_lr * q.quantum_lr_scale},
            {"params": [self.q_output_scales], "lr": base_lr * q.output_scale_lr_scale,
             "weight_decay": q.output_scale_weight_decay},
        ]

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        inputs = self.projection(self._encode_history(sequence))
        z = self.circuit(inputs, self.q_weights, self.q_input_scales)
        return z * self.q_output_scales


class QuantumKitchenSinks(nn.Module):
    """Wilson et al. (2018), Fig. 6. Compute the mean bits of E fixed P4 maps."""

    def __init__(
        self, input_size: int, quantum: QuantumQConfig, torch_device: torch.device | None,
        syndrome_indices: tuple[int, ...],
    ):
        super().__init__()
        import pennylane as qml

        continuous, _ = _split_feature_indices(
            input_size, syndrome_indices, quantum.use_syndrome_split,
        )
        self.quantum_backend = "default.qubit"
        self.feature_names = tuple(
            f"qks_{episode}_bit_{wire}"
            for episode in range(quantum.qks_episodes) for wire in range(4)
        )
        self.output_size = len(self.feature_names)
        self.register_buffer("indices", torch.tensor(continuous, dtype=torch.long))
        # Draw once per agent. All clients and both DQN networks use this same map.
        self.register_buffer(
            "projection", torch.randn(self.output_size, len(continuous)) / math.sqrt(len(continuous)),
        )
        self.register_buffer("bias", 2 * math.pi * torch.rand(self.output_size))

        @qml.qnode(qml.device("default.qubit", wires=4), interface="torch", diff_method=None)
        def p4(angles):
            qml.AngleEmbedding(angles, wires=range(4), rotation="X")
            for pair in ((0, 2), (1, 3), (0, 1), (2, 3)):
                qml.CNOT(wires=pair)
            return [qml.expval(qml.PauliZ(w)) for w in range(4)]

        self.circuit = p4

    @torch.no_grad()
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = observations.to(self.projection).index_select(-1, self.indices)
        angles = F.linear(x, self.projection, self.bias).reshape(-1, 4)
        z = torch.stack(self.circuit(angles), dim=-1)
        # P(bit=1) is the infinite-shot mean of a binary computational-basis readout.
        return ((1 - z) / 2).reshape(-1, self.output_size).to(observations)


class QuantumFeatureExtractor(nn.Module):
    """Frozen random feature map of one normalized observation, independent of Q."""

    def __init__(
        self,
        input_size: int,
        quantum: QuantumQConfig,
        torch_device: torch.device | None = None,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__()
        self.circuit = _QuantumCircuit(quantum, torch_device, trainable=False)
        self.quantum_backend = self.circuit.quantum_backend
        self.feature_names = self.circuit.feature_names
        self.output_size = self.circuit.n_observables
        self.angle_scale = quantum.angle_scale
        continuous, _ = _split_feature_indices(
            input_size, syndrome_indices, quantum.use_syndrome_split,
        )
        n, depth = quantum.n_qubits, quantum.n_layers
        # These quantities must remain fixed for the lifetime of the replay buffer.
        # They are sampled inside the agent's seeded context and saved in checkpoints.
        self.register_buffer("indices", torch.tensor(continuous, dtype=torch.long))
        self.register_buffer(
            "projection", F.normalize(torch.randn(n, len(continuous)), dim=1),
        )
        self.register_buffer(
            "weights",
            torch.empty(depth + 1, n, 2).uniform_(quantum.init_low, quantum.init_high),
        )
        self.register_buffer(
            "input_scales", torch.ones(depth if quantum.data_reuploading else 1, n),
        )

    @torch.no_grad()
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Map [batch, raw_features] to X (optional), Z and ZZ (optional) means."""
        x = observations.to(self.projection).index_select(-1, self.indices)
        angles = self.angle_scale * torch.tanh(F.linear(x, self.projection))
        features = self.circuit(angles, self.weights, self.input_scales)
        return features.to(observations)


class QuantumFeatureQNetwork(RecurrentQNetwork):
    """Classical GRU and Q head with an auxiliary feature vector for the latest window."""

    extractor_class = QuantumFeatureExtractor

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        action_count: int,
        quantum: QuantumQConfig,
        torch_device: torch.device | None = None,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__(input_size, hidden_size, action_count)
        self.raw_size = input_size
        self.extractor = self.extractor_class(
            input_size, quantum, torch_device, syndrome_indices,
        )
        self.feature_adapter = nn.Linear(self.extractor.output_size, hidden_size, bias=False)
        # Start at the seeded GRU baseline. TD gradients learn the feature contribution.
        nn.init.zeros_(self.feature_adapter.weight)

    def forward(
        self, sequence: torch.Tensor, *, zero_quantum: bool = False,
    ) -> torch.Tensor:
        width = sequence.size(-1)
        if width not in (self.raw_size, self.raw_size + self.extractor.output_size):
            raise ValueError(
                f"Expected {self.raw_size} observation columns or "
                f"{self.raw_size + self.extractor.output_size} with cached features, got {width}."
            )
        raw = sequence[..., :self.raw_size]
        hidden = self._encode_history(raw)
        if not zero_quantum:
            # Direct callers may supply raw sequences. The controller and replay
            # supply cached measurements, so TD updates never execute the circuit.
            features = (
                self.extractor(raw[:, -1, :])
                if width == self.raw_size
                else sequence[:, -1, self.raw_size:]
            )
            hidden = hidden + self.feature_adapter(features)
        return self.head(hidden)


class KitchenSinksQNetwork(QuantumFeatureQNetwork):
    extractor_class = QuantumKitchenSinks


class HybridLSTMVQCQNetwork(_BaseSyndromeRecurrentQNetwork):
    """Quantum-Native Multi-Basis Re-uploading HQ-DRDQN with Syndrome Split.

    Architecture:
      1. LayerNorm(D) -> Split continuous vs discrete syndrome features
      2. Continuous GRU/LSTM -> Bounded injective angle encoder (pi/2 * tanh)
      3. Data Re-uploading VQC (n_qubits=6, L=3) with optional NISQ depolarizing
         noise and non-commuting multi-basis readout: PauliX + PauliZ + PauliZ@PauliZ
      4. Trainable Output Scaling (with gentle L2 weight decay) + Syndrome Embedding
      5. Raw Q-value Head (standard MLP or Dueling)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        action_count: int,
        quantum: QuantumQConfig,
        torch_device: torch.device | None = None,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            action_count=action_count,
            quantum=quantum,
            syndrome_indices=syndrome_indices,
        )
        self._vqc = _QuantumCircuit(quantum, torch_device, trainable=True)
        self.quantum_backend = self._vqc.quantum_backend
        self.quantum_diff_method = self._vqc.quantum_diff_method
        n_layers, n_qubits = quantum.n_layers, quantum.n_qubits
        self.q_weights = nn.Parameter(torch.empty(n_layers + 1, n_qubits, 2))
        nn.init.uniform_(self.q_weights, a=quantum.init_low, b=quantum.init_high)

        scale_layers = n_layers if quantum.data_reuploading else 1
        self.q_input_scales = nn.Parameter(torch.ones(scale_layers, n_qubits))

        self.n_observables = self._vqc.n_observables
        self.q_output_scales = nn.Parameter(torch.ones(self.n_observables))
        self.q_output_bias = nn.Parameter(torch.zeros(self.n_observables))

        self._build_head(self.n_observables, hidden_size, action_count, quantum)

    def core_parameter_count(self) -> int:
        return (
            self.q_weights.numel()
            + self.q_input_scales.numel()
            + self.q_output_scales.numel()
            + self.q_output_bias.numel()
        )

    def parameter_groups(self, base_lr: float) -> list[dict]:
        """Separate learning rates for classical backbone, VQC, and output scaling."""
        quantum_params = [self.q_weights, self.q_input_scales]
        scale_params = [self.q_output_scales, self.q_output_bias]
        gate_params = [self.residual_gate] if self.residual_gate is not None else []
        special_ids = {id(p) for p in (*quantum_params, *scale_params, *gate_params)}
        classical_params = [p for p in self.parameters() if id(p) not in special_ids]

        groups: list[dict] = []
        if classical_params:
            groups.append({"params": classical_params, "lr": base_lr})
        groups.append({
            "params": quantum_params,
            "lr": base_lr * self.quantum_config.quantum_lr_scale,
        })
        groups.append({
            "params": scale_params,
            "lr": base_lr * self.quantum_config.output_scale_lr_scale,
            "weight_decay": self.quantum_config.output_scale_weight_decay,
        })
        if gate_params:
            groups.append({
                "params": gate_params,
                "lr": base_lr * self.quantum_config.output_scale_lr_scale,
            })
        return groups

    def _run_vqc(self, compressed: torch.Tensor) -> torch.Tensor:
        return self._vqc(compressed, self.q_weights, self.q_input_scales)

    def forward(
        self,
        sequence: torch.Tensor,
        *,
        zero_quantum: bool = False,
    ) -> torch.Tensor:
        hidden, compressed, synd_emb = self._encode_sequence(sequence)
        if zero_quantum:
            q_scaled = torch.zeros(
                (compressed.shape[0], self.n_observables),
                device=compressed.device,
                dtype=compressed.dtype,
            )
        else:
            q_features = self._run_vqc(compressed)
            q_scaled = q_features * self.q_output_scales + self.q_output_bias
        return self._apply_head(q_scaled, hidden, synd_emb)


class ClassicalBottleneckQNetwork(_BaseSyndromeRecurrentQNetwork):
    """Parameter-matched classical surrogate of HybridLSTMVQCQNetwork for fair ablation."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        action_count: int,
        quantum: QuantumQConfig,
        syndrome_indices: tuple[int, ...] = (),
    ):
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            action_count=action_count,
            quantum=quantum,
            syndrome_indices=syndrome_indices,
        )
        n_qubits = quantum.n_qubits
        self.n_observables = n_qubits * (
            1 + int(quantum.use_x_observables) + int(quantum.use_zz_observables)
        )
        self.core_bottleneck = nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh(),
            nn.Linear(n_qubits, self.n_observables),
        )
        self._build_head(self.n_observables, hidden_size, action_count, quantum)

    def core_parameter_count(self) -> int:
        return sum(p.numel() for p in self.core_bottleneck.parameters())

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        hidden, compressed, synd_emb = self._encode_sequence(sequence)
        core_out = self.core_bottleneck(compressed)
        return self._apply_head(core_out, hidden, synd_emb)


HybridQuantumRecurrentQNetwork = HybridLSTMVQCQNetwork


def build_q_network(
    input_size: int,
    action_count: int,
    config: RecurrentDQNConfig,
    torch_device: torch.device | None = None,
    syndrome_indices: tuple[int, ...] = (),
) -> nn.Module:
    """Select a Q-network using only the supplied config object."""
    if config.network_type == "gru":
        return RecurrentQNetwork(
            input_size, config.hidden_size, action_count,
        )
    if config.network_type == "classical_bottleneck":
        return ClassicalBottleneckQNetwork(
            input_size,
            config.hidden_size,
            action_count,
            config.quantum,
            syndrome_indices=syndrome_indices,
        )
    if config.network_type in QUANTUM_NETWORKS:
        network = {
            "quantum_features": QuantumFeatureQNetwork,
            "gru_quantum_q": GRUQuantumQNetwork,
            "qks_features": KitchenSinksQNetwork,
        }.get(config.network_type, HybridLSTMVQCQNetwork)
        return network(
            input_size,
            config.hidden_size,
            action_count,
            config.quantum,
            torch_device=torch_device,
            syndrome_indices=syndrome_indices,
        )
    raise ValueError(f"Unknown Q-network: {config.network_type!r}")


class RecurrentDQNAgent:
    def __init__(
        self,
        input_size: int,
        action_count: int,
        config: RecurrentDQNConfig,
        seed: int,
        syndrome_indices: tuple[int, ...] = (),
    ):
        self.config = config
        requested = torch.device(config.device)
        is_hybrid = config.network_type in QUANTUM_NETWORKS
        if requested.type == "cuda" and not torch.cuda.is_available():
            if is_hybrid and config.quantum.backend == "lightning.gpu":
                raise RuntimeError(
                    "Hybrid Q-network requested lightning.gpu on CUDA, but "
                    "torch.cuda.is_available() is False."
                )
            requested = torch.device("cpu")
        if is_hybrid and config.quantum.backend == "lightning.gpu":
            if requested.type == "cuda" and requested.index not in (None, 0):
                raise ValueError(
                    "For lightning.gpu use cuda:0 (the first visible NVIDIA GPU). "
                    "Select another physical GPU using CUDA_VISIBLE_DEVICES first."
                )
            if requested.type != "cuda":
                raise ValueError("Quantum lightning.gpu requires agent.device=cuda.")
        self.device = requested
        self.input_size = input_size
        self.action_count = action_count
        self.syndrome_indices = tuple(syndrome_indices)
        self._rng = np.random.default_rng(seed)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy = build_q_network(
                input_size,
                action_count,
                config,
                torch_device=self.device,
                syndrome_indices=self.syndrome_indices,
            ).to(self.device)
            self.target = build_q_network(
                input_size,
                action_count,
                config,
                torch_device=self.device,
                syndrome_indices=self.syndrome_indices,
            ).to(self.device)
        # Observations arrive as NumPy arrays. Keep a CPU feature map next to
        # them even when the trainable GRU runs on CUDA.
        for network in (self.policy, self.target):
            if (isinstance(network, QuantumFeatureQNetwork)
                    and network.extractor.quantum_backend != "lightning.gpu"):
                network.extractor.cpu()
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        if is_hybrid and self.device.type == "cuda":
            for network in (self.policy, self.target):
                if not all(p.is_cuda for p in network.parameters()):
                    raise RuntimeError("Some hybrid network parameters are not on CUDA.")

        if hasattr(self.policy, "parameter_groups"):
            param_groups = self.policy.parameter_groups(config.learning_rate)
            self.optimizer = torch.optim.Adam(param_groups)
        else:
            self.optimizer = torch.optim.Adam(
                self.policy.parameters(),
                lr=config.learning_rate,
            )

        if config.prioritized_replay:
            self.replay: ReplayBuffer | PrioritizedReplayBuffer = PrioritizedReplayBuffer(
                config.replay_capacity,
                seed + 1,
                alpha=config.per_alpha,
                epsilon=config.per_epsilon,
            )
        else:
            self.replay = ReplayBuffer(config.replay_capacity, seed + 1)

        self.decision_steps = 0
        self.training_steps = 0
        self.last_loss = float("nan")
        self.policy_loaded = False

    @property
    def epsilon(self) -> float:
        progress = min(
            self.decision_steps / max(self.config.epsilon_decay_steps, 1),
            1.0,
        )
        return (
            self.config.epsilon_start
            + progress
            * (self.config.epsilon_end - self.config.epsilon_start)
        )

    @property
    def per_beta(self) -> float:
        progress = min(
            self.training_steps / max(self.config.per_beta_steps, 1),
            1.0,
        )
        return (
            self.config.per_beta_start
            + progress * (1.0 - self.config.per_beta_start)
        )

    @property
    def ready(self) -> bool:
        return self.policy_loaded or len(self.replay) >= max(
            self.config.warmup_transitions,
            self.config.batch_size,
        )

    @property
    def quantum_feature_names(self) -> tuple[str, ...]:
        if isinstance(self.policy, QuantumFeatureQNetwork):
            return self.policy.extractor.feature_names
        return ()

    def encode_observation(self, observation: np.ndarray) -> np.ndarray:
        """Append fixed features once, before storing a window in history or replay."""
        if not isinstance(self.policy, QuantumFeatureQNetwork):
            return observation
        width = observation.shape[-1]
        if width == self.input_size + self.policy.extractor.output_size:
            return observation
        if width != self.input_size:
            raise ValueError(f"Expected {self.input_size} observation features, got {width}.")
        extractor = self.policy.extractor
        raw = torch.as_tensor(observation, dtype=torch.float32, device=extractor.projection.device)
        features = extractor(raw.reshape(-1, width)).cpu().numpy()
        return np.concatenate(
            (observation, features.reshape(*observation.shape[:-1], -1)), axis=-1,
        ).astype(np.float32, copy=False)

    def act(
        self,
        state_sequence: np.ndarray,
        explore: bool = True,
    ) -> tuple[int, np.ndarray]:
        self.decision_steps += 1
        was_training = self.policy.training
        self.policy.eval()
        try:
            with torch.no_grad():
                sequence = torch.as_tensor(
                    state_sequence,
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(0)
                q_values = self.policy(sequence)[0].detach().cpu().numpy()
        finally:
            if was_training:
                self.policy.train()
        if explore and self._rng.random() < self.epsilon:
            action = int(self._rng.integers(self.action_count))
        else:
            action = int(np.argmax(q_values))
        return action, q_values.astype(np.float32)

    def remember(
        self,
        state_sequence: np.ndarray,
        action: int,
        reward: float,
        next_sequence: np.ndarray,
        done: bool = False,
    ) -> None:
        # Direct offline callers can provide raw sequences. Online histories
        # already contain measurements from the original observation time.
        if isinstance(self.policy, QuantumFeatureQNetwork):
            state_sequence = self.encode_observation(state_sequence)
            next_sequence = self.encode_observation(next_sequence)
        self.replay.append(
            Transition(
                state_sequence=np.asarray(
                    state_sequence,
                    dtype=np.float32,
                ).copy(),
                action=int(action),
                reward=float(reward),
                next_sequence=np.asarray(
                    next_sequence,
                    dtype=np.float32,
                ).copy(),
                done=bool(done),
            )
        )

    def maybe_train(self) -> float:
        minimum_replay = max(
            self.config.warmup_transitions,
            self.config.batch_size,
        )
        if len(self.replay) < minimum_replay:
            return float("nan")
        if self.decision_steps % self.config.train_every:
            return float("nan")

        self.policy.train()
        self.target.eval()

        if isinstance(self.replay, PrioritizedReplayBuffer):
            batch, indices, is_weights_np = self.replay.sample(
                self.config.batch_size,
                beta=self.per_beta,
            )
            is_weights = torch.as_tensor(
                is_weights_np,
                dtype=torch.float32,
                device=self.device,
            )
        else:
            batch = self.replay.sample(self.config.batch_size)
            indices = None
            is_weights = None

        states = torch.as_tensor(
            np.stack([item.state_sequence for item in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            [item.action for item in batch],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.as_tensor(
            [item.reward for item in batch],
            dtype=torch.float32,
            device=self.device,
        )
        next_states = torch.as_tensor(
            np.stack([item.next_sequence for item in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.as_tensor(
            [item.done for item in batch],
            dtype=torch.float32,
            device=self.device,
        )

        predicted = self.policy(states).gather(
            1,
            actions.unsqueeze(1),
        ).squeeze(1)
        with torch.no_grad():
            next_actions = self.policy(next_states).argmax(
                dim=1,
                keepdim=True,
            )
            next_values = self.target(next_states).gather(
                1,
                next_actions,
            ).squeeze(1)
            expected = rewards + (
                self.config.gamma * (1.0 - dones) * next_values
            )

        elementwise_loss = F.smooth_l1_loss(
            predicted,
            expected,
            reduction="none",
        )
        if is_weights is not None:
            loss = (is_weights * elementwise_loss).mean()
        else:
            loss = elementwise_loss.mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(
                self.policy.parameters(),
                self.config.gradient_clip_norm,
            )
        self.optimizer.step()

        if isinstance(self.replay, PrioritizedReplayBuffer) and indices is not None:
            td_errors = (predicted - expected).detach().abs().cpu().numpy()
            self.replay.update_priorities(indices, td_errors)

        self.training_steps += 1
        self.last_loss = float(loss.item())

        if self.config.target_tau > 0.0:
            tau = self.config.target_tau
            with torch.no_grad():
                for target_p, policy_p in zip(
                    self.target.parameters(),
                    self.policy.parameters(),
                ):
                    target_p.lerp_(policy_p, tau)
        elif (
            self.training_steps
            % self.config.target_sync_interval
            == 0
        ):
            self.target.load_state_dict(self.policy.state_dict())
        return self.last_loss

    def diagnostics(self, prefix: str) -> dict[str, float]:
        metrics = {
            f"{prefix}_epsilon": self.epsilon,
            f"{prefix}_replay_size": float(len(self.replay)),
            f"{prefix}_training_steps": float(self.training_steps),
            f"{prefix}_loss": (
                self.last_loss
                if math.isfinite(self.last_loss)
                else float("nan")
            ),
        }
        if isinstance(self.policy, QuantumFeatureQNetwork):
            metrics[f"{prefix}_quantum_feature_dim"] = float(self.policy.extractor.output_size)
            metrics[f"{prefix}_feature_adapter_norm"] = float(
                self.policy.feature_adapter.weight.detach().norm().item()
            )
        if isinstance(self.policy, GRUQuantumQNetwork):
            metrics[f"{prefix}_quantum_q_dim"] = float(self.action_count)
            metrics[f"{prefix}_quantum_weight_norm"] = self.policy.q_weights.detach().norm().item()
            metrics[f"{prefix}_quantum_scale_norm"] = self.policy.q_output_scales.detach().norm().item()
        return metrics

    def state_dict(self, include_replay: bool = True) -> dict:
        state = {
            "schema_version": 5,
            "network_type": self.config.network_type,
            "input_size": self.input_size,
            "action_count": self.action_count,
            "syndrome_indices": list(self.syndrome_indices),
            "config": asdict(self.config),
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "decision_steps": self.decision_steps,
            "training_steps": self.training_steps,
            "last_loss": self.last_loss,
            "rng_state": self._rng.bit_generator.state,
            "policy_loaded": self.policy_loaded,
            "policy_ready": self.ready,
        }
        if include_replay:
            state["replay"] = self.replay.state_dict()
        return state

    def load_state_dict(
        self,
        state: dict,
        *,
        policy_only: bool = False,
        strict: bool = True,
    ) -> None:
        saved_input = int(state.get("input_size", self.input_size))
        saved_actions = int(state.get("action_count", self.action_count))
        if strict and saved_input != self.input_size:
            raise ValueError(
                "DRL checkpoint input_size does not match the current "
                f"feature schema: {saved_input} != {self.input_size}."
            )
        if strict and saved_actions != self.action_count:
            raise ValueError(
                "DRL checkpoint action_count does not match the current "
                f"action space: {saved_actions} != {self.action_count}."
            )
        saved_network_type = state.get(
            "network_type", state.get("config", {}).get("network_type", "gru"),
        )
        hybrid_aliases = HYBRID_Q_NETWORKS
        same_family = (
            saved_network_type == self.config.network_type
            or (
                saved_network_type in hybrid_aliases
                and self.config.network_type in hybrid_aliases
            )
        )
        if not same_family:
            raise ValueError(
                f"Checkpoint Q-network is {saved_network_type!r}, but current "
                f"config selects {self.config.network_type!r}. Choose a matching "
                "network_type or start a new run."
            )
        if strict and policy_only and isinstance(self.policy, (QuantumFeatureQNetwork, GRUQuantumQNetwork)):
            # Shape-compatible circuits can still assign different meanings to the
            # same cached columns. Preserve the training map at deployment.
            saved_quantum = state["config"]["quantum"]
            for key in (
                "embedding_rotation", "entangling_gate", "entanglement_ranges",
                "angle_scale", "data_reuploading", "use_x_observables",
                "use_zz_observables", "use_syndrome_split",
            ):
                if saved_quantum[key] != getattr(self.config.quantum, key):
                    raise ValueError(f"Quantum setting {key!r} differs from checkpoint.")
        if strict and not policy_only and "config" in state:
            saved_config = dict(state["config"])
            current_config = asdict(self.config)
            if "quantum" in saved_config:
                saved_config["quantum"] = dict(saved_config["quantum"])
                saved_config["quantum"].setdefault("qks_episodes", QuantumQConfig().qks_episodes)
            saved_config.pop("device", None)
            current_config.pop("device", None)
            schema_ver = int(state.get("schema_version", 2))
            if schema_ver < 3:
                saved_config.setdefault("network_type", "gru")
                saved_config.setdefault("quantum", asdict(QuantumQConfig()))
            if schema_ver < 5:
                for key, val in asdict(RecurrentDQNConfig()).items():
                    saved_config.setdefault(key, val)
                if isinstance(saved_config.get("quantum"), dict):
                    for key, val in asdict(QuantumQConfig()).items():
                        saved_config["quantum"].setdefault(key, val)
            if saved_config != current_config:
                raise ValueError(
                    "DRL training configuration differs from the resume "
                    "checkpoint (device may differ, learning settings may not)."
                )
        self.policy.load_state_dict(state["policy"])
        self.policy_loaded = bool(
            policy_only
            or state.get("policy_loaded", False)
            or (
                "replay" not in state
                and state.get("policy_ready", False)
            )
        )
        if policy_only:
            self.target.load_state_dict(state["policy"])
            self.policy.eval()
            self.target.eval()
            return

        self.target.load_state_dict(state.get("target", state["policy"]))
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
            for optimizer_state in self.optimizer.state.values():
                for key, value in optimizer_state.items():
                    if torch.is_tensor(value):
                        optimizer_state[key] = value.to(self.device)
        if "replay" in state:
            self.replay.load_state_dict(state["replay"])
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]
        self.decision_steps = int(state.get("decision_steps", 0))
        self.training_steps = int(state.get("training_steps", 0))
        self.last_loss = float(state.get("last_loss", float("nan")))
        self.target.eval()
