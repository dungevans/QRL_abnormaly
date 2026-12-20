"""Regression tests for quantum observation features and classical Double DQN."""

import copy
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.splitfed.config import QuantumQConfig, RecurrentDQNConfig, load_config
from src.splitfed.defense import HierarchicalDefenseController
from src.splitfed.defense.rl import RecurrentDQNAgent


CONFIG = Path(__file__).resolve().parents[1] / "configs/meddialog/gatedef_t5_med_mtba.yaml"


@unittest.skipUnless(find_spec("pennylane"), "requires PennyLane")
class QuantumFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.config = RecurrentDQNConfig(
            network_type="quantum_features", hidden_size=12, batch_size=2,
            warmup_transitions=2, quantum=QuantumQConfig(n_qubits=4, n_layers=2),
        )
        self.raw = np.random.default_rng(1).normal(size=(3, 9)).astype(np.float32)

    def agent(self, config=None, seed=7):
        return RecurrentDQNAgent(
            9, 5, config or self.config, seed=seed, syndrome_indices=(0, 1),
        )

    def test_only_behavior_enters_the_circuit_and_initial_q_matches_gru(self):
        agent = self.agent()
        gru = self.agent(replace(self.config, network_type="gru"))
        encoded = agent.encode_observation(self.raw)
        self.assertEqual(encoded.shape, (3, 21))
        self.assertIs(agent.encode_observation(encoded), encoded)
        np.testing.assert_array_equal(encoded[:, :9], self.raw)
        self.assertTrue(np.all(np.abs(encoded[:, 9:]) <= 1.00001))
        self.assertFalse(np.allclose(encoded[0, 9:], encoded[1, 9:]))
        other = self.raw.copy()
        other[:, :2] += 1.0
        np.testing.assert_array_equal(agent.encode_observation(other)[:, 9:], encoded[:, 9:])
        self.assertFalse(list(agent.policy.extractor.parameters()))
        np.testing.assert_array_equal(
            agent.act(encoded, explore=False)[1], gru.act(self.raw, explore=False)[1],
        )

    def test_cached_replay_learns_without_evaluating_either_circuit(self):
        agent = self.agent()
        encoded = agent.encode_observation(self.raw)
        frozen = copy.deepcopy(agent.policy.extractor.state_dict())
        agent.remember(self.raw, 0, 1.0, encoded)
        with (
            patch.object(agent.policy.extractor, "forward", side_effect=AssertionError),
            patch.object(agent.target.extractor, "forward", side_effect=AssertionError),
        ):
            agent.remember(encoded, 2, -1.0, encoded, done=True)
            agent.act(encoded, explore=False)
            self.assertTrue(np.isfinite(agent.maybe_train()))
        for item in agent.replay.state_dict()["items"]:
            np.testing.assert_array_equal(item["state_sequence"], encoded)
            np.testing.assert_array_equal(item["next_sequence"], encoded)
        metrics = agent.diagnostics("risk")
        self.assertEqual(metrics["risk_quantum_feature_dim"], 12)
        self.assertGreater(metrics["risk_feature_adapter_norm"], 0.0)
        torch.testing.assert_close(agent.policy.extractor.state_dict(), frozen, rtol=0, atol=0)
        batch = torch.from_numpy(encoded).unsqueeze(0)
        prediction = agent.policy(batch)
        torch.testing.assert_close(prediction, agent.policy(batch[:, :, :9]))
        self.assertFalse(torch.allclose(prediction, agent.policy(batch, zero_quantum=True)))

    def test_resume_and_policy_only_keep_the_same_feature_map(self):
        agent = self.agent()
        encoded = agent.encode_observation(self.raw)
        for i in range(4):
            agent.remember(encoded, i, float(i), encoded)
        agent.maybe_train()
        state = copy.deepcopy(agent.state_dict())
        for policy_only in (True, False):
            restored = self.agent(seed=23)
            restored.load_state_dict(state, policy_only=policy_only)
            np.testing.assert_array_equal(restored.encode_observation(self.raw), encoded)
            np.testing.assert_array_equal(
                agent.act(self.raw, explore=False)[1], restored.act(self.raw, explore=False)[1],
            )
            if policy_only:
                self.assertEqual(len(restored.replay), 0)
            else:
                self.assertEqual(restored.maybe_train(), agent.maybe_train())
        with self.assertRaisesRegex(ValueError, "matching network_type"):
            self.agent(replace(self.config, network_type="gru")).load_state_dict(state)
        changed = replace(self.config.quantum, embedding_rotation="X")
        with self.assertRaisesRegex(ValueError, "embedding_rotation"):
            self.agent(replace(self.config, quantum=changed)).load_state_dict(state, policy_only=True)

    def test_controller_runs_circuit_once_per_new_window_even_after_resume(self):
        cfg = load_config(CONFIG, [
            "attacks.enabled=false", "defense.features.include_parameters=false",
            "defense.risk_agent.device=cpu", "defense.risk_agent.batch_size=2",
            "defense.risk_agent.warmup_transitions=2", "defense.risk_agent.train_every=1",
        ])
        self.assertEqual(cfg.defense.phase_agent.network_type, "gru")
        controller = HierarchicalDefenseController(cfg, {})
        phase = controller.start_round(1, None)
        self.assertIsNone(controller.phase_agent)

        def observe(ctrl, i):
            return ctrl.observe_client(
                0, {}, {}, {"activation_mean": 0.1 * i, "gradient_mean": 0.2},
                phase, 0.0, 0.0, False, 1,
            )

        first = observe(controller, 0)
        width = len(first.observation)
        self.assertEqual(controller.risk_agent.input_size, width)
        history = controller.clients[0].observation_history[-1]
        self.assertEqual(history.size, width + 12)
        row = controller.trace[0]
        self.assertEqual(sum(k.startswith("obs_") for k in row), width)
        self.assertEqual(sum(k.startswith("qfeat_") for k in row), 12)
        self.assertEqual(row["qfeat_x_0"], history[width])
        self.assertEqual(row["qfeat_zz_3_0"], history[-1])
        restored = HierarchicalDefenseController(cfg, {})
        restored.load_state_dict(copy.deepcopy(controller.state_dict()))
        extractor = restored.risk_agent.policy.extractor
        with patch.object(extractor, "forward", wraps=extractor.forward) as forward:
            for i in range(1, 5):
                decision = observe(restored, i)
                self.assertEqual(len(decision.observation), width)
            self.assertEqual(forward.call_count, 4)
        self.assertEqual(restored.risk_agent.training_steps, 3)

    def test_phase_agent_and_non_learning_policies(self):
        cfg = load_config(CONFIG, [
            "attacks.enabled=false", "defense.phase_mode=agent",
            "defense.phase_agent.device=cpu", "defense.risk_agent.device=cpu",
            "defense.policy_mode=heuristic", "defense.features.include_parameters=false",
        ])
        controller = HierarchicalDefenseController(cfg, {})
        phase = controller.start_round(1, None)
        self.assertEqual(controller.phase_agent.quantum_feature_names, ())
        decision = controller.observe_client(
            0, {}, {}, {"activation_mean": 0.2}, phase, 0.0, 0.0, False, 1,
        )
        self.assertFalse(decision.quantum_features)
        self.assertEqual(len(controller.risk_agent.replay), 0)

    def test_finite_shots_are_reused_and_measurements_are_configurable(self):
        quantum = replace(self.config.quantum, shots=64, use_x_observables=False)
        agent = self.agent(replace(self.config, quantum=quantum))
        encoded = agent.encode_observation(self.raw[0])
        self.assertEqual(encoded.shape, (9 + 8,))
        self.assertTrue(np.all(np.isfinite(encoded)))
        self.assertIs(agent.encode_observation(encoded), encoded)

    def test_previous_networks_still_accept_raw_sequences(self):
        for name in ("gru", "classical_bottleneck", "hybrid_lstm_vqc", "hybrid_qdrqn"):
            with self.subTest(network_type=name):
                agent = self.agent(replace(self.config, network_type=name))
                self.assertIs(agent.encode_observation(self.raw), self.raw)
                scores = agent.policy(torch.from_numpy(self.raw).unsqueeze(0))
                self.assertEqual(scores.shape, (1, 5))
                scores.sum().backward()
                if name.startswith("hybrid"):
                    self.assertTrue(torch.isfinite(agent.policy.q_weights.grad).all())
