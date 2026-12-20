"""Small CPU checks for the two MedDialog policies. No T5 model or dataset required."""

import copy
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.splitfed.config import load_config
from src.splitfed.defense import HierarchicalDefenseController
from src.splitfed.defense.rl import RecurrentDQNAgent


CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "meddialog"


def config(method, *overrides):
    return load_config(CONFIGS / f"gatedef_t5_med_{method}.yaml", [
        "defense.risk_agent.device=cpu", *overrides,
    ])


class MedDialogConfigsTest(unittest.TestCase):
    def test_only_risk_network_and_run_identifiers_differ(self):
        a, b = (config(method).to_dict() for method in ("gru_quantum_q", "qks_features"))
        self.assertEqual(a["data"]["name"], "MEDDIALOG")
        self.assertEqual(a["paths"]["dataset_dir"], "OpenMed/MedDialog")
        self.assertNotEqual(a["paths"].pop("output_dir"), b["paths"].pop("output_dir"))
        for cfg in (a, b):
            cfg["experiment"].pop("name")
            cfg["defense"]["risk_agent"].pop("network_type")
            cfg["defense"]["risk_agent"].pop("quantum")
        self.assertEqual(a, b)

    def test_reject_incompatible_shapes(self):
        with self.assertRaisesRegex(ValueError, "one qubit per action"):
            config("gru_quantum_q", "defense.risk_agent.quantum.n_qubits=4")
        with self.assertRaisesRegex(ValueError, "qks_episodes"):
            config("qks_features", "defense.risk_agent.quantum.qks_episodes=0")


@unittest.skipUnless(find_spec("pennylane"), "requires PennyLane")
class MedDialogQuantumTest(unittest.TestCase):
    def setUp(self):
        self.sequence = torch.randn(3, 8, 89, generator=torch.Generator().manual_seed(8))

    def agent(self, method, seed=123):
        cfg = config(method, "defense.risk_agent.batch_size=2",
                     "defense.risk_agent.warmup_transitions=2").defense.risk_agent
        return RecurrentDQNAgent(89, 5, cfg, seed=seed, syndrome_indices=(0, 1, 2, 3, 4))

    def test_quantum_q_equals_scaled_observables_and_backpropagates(self):
        agent = self.agent("gru_quantum_q")
        net = agent.policy
        with torch.no_grad():
            net.q_output_scales.copy_(torch.tensor([1., -2., 0.25, 3., 0.]))
        q = net(self.sequence)
        self.assertEqual(q.shape, (3, 5))
        x = net.projection(net._encode_history(self.sequence))
        z = net.circuit(x, net.q_weights, net.q_input_scales)
        torch.testing.assert_close(q, z * net.q_output_scales)
        self.assertTrue((q[:, 4] == 0).all())
        torch.testing.assert_close(q[:1], net(self.sequence[:1]), atol=1e-6, rtol=1e-5)
        q.sum().backward()
        for p in (net.q_weights, net.q_input_scales, net.q_output_scales,
                  net.projection.weight, net.gru.weight_hh_l0):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)
        self.assertEqual(agent.diagnostics("risk")["risk_quantum_q_dim"], 5)

    def test_direct_readout_matches_full_three_layer_circuit(self):
        import pennylane as qml

        net = self.agent("gru_quantum_q").policy
        x = net.projection(net._encode_history(self.sequence[:1]))[0].detach()

        @qml.qnode(qml.device("default.qubit", wires=5), interface="torch")
        def reference():
            for layer in range(3):
                for wire in range(5):
                    qml.RX(torch.atan(x[wire] * net.q_input_scales[layer, wire]), wire)
                    qml.RY(net.q_weights[2 * layer, wire], wire)
                    rz = net.q_weights[2 * layer + 1, wire] if layer < 2 else 0.71
                    qml.RZ(rz, wire)
                for wire in range(5):
                    qml.CZ(wires=[wire, (wire + 1) % 5])
            return [qml.expval(qml.PauliZ(w)) for w in range(5)]

        expected = torch.stack(reference()).float() * net.q_output_scales
        torch.testing.assert_close(net(self.sequence[:1])[0], expected, rtol=1e-5, atol=1e-6)

    def test_qks_matches_p4_cnot_parities_and_reuses_cached_features(self):
        agent = self.agent("qks_features")
        net = agent.policy
        extract = net.extractor
        self.assertFalse(list(extract.parameters()))
        encoded = torch.from_numpy(agent.encode_observation(self.sequence.numpy()))
        self.assertEqual(encoded.shape, (3, 8, 121))
        # For RX inputs, <Z_i> = cos(theta_i). CNOT maps bits to XOR parities.
        theta = self.sequence[..., 5:] @ extract.projection.T + extract.bias
        a, b, c, d = theta.reshape(3, 8, 8, 4).cos().unbind(-1)
        parity = torch.stack((a, a*b, a*c, a*b*c*d), dim=-1)
        expected = (1 - parity.flatten(-2)) / 2
        torch.testing.assert_close(encoded[..., 89:], expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(agent.quantum_feature_names), 32)
        self.assertEqual(net.feature_adapter.weight.norm().item(), 0)
        with patch.object(extract, "forward", side_effect=AssertionError), patch.object(
            agent.target.extractor, "forward", side_effect=AssertionError,
        ):
            for i in range(2):
                agent.remember(encoded[i].numpy(), i, 1.0, encoded[i + 1].numpy())
            net(encoded).sum().backward()
            self.assertGreater(net.feature_adapter.weight.grad.norm().item(), 0)
            self.assertTrue(np.isfinite(agent.maybe_train()))
        self.assertGreater(net.feature_adapter.weight.norm().item(), 0)
        torch.testing.assert_close(net(encoded), net(self.sequence))
        self.assertFalse(torch.allclose(net(encoded), net(encoded, zero_quantum=True)))

    def test_direct_double_dqn_step_and_both_checkpoint_formats(self):
        for method in ("gru_quantum_q", "qks_features"):
            with self.subTest(method=method):
                agent = self.agent(method)
                original = copy.deepcopy(agent.policy.state_dict())
                for i in range(2):
                    agent.remember(self.sequence[i].numpy(), i, -1., self.sequence[i+1].numpy())
                self.assertTrue(np.isfinite(agent.maybe_train()))
                if method == "gru_quantum_q":
                    self.assertFalse(torch.equal(agent.policy.q_weights, original["q_weights"]))
                else:
                    torch.testing.assert_close(agent.policy.extractor.projection, original["extractor.projection"])
                saved = copy.deepcopy(agent.state_dict())
                for policy_only in (False, True):
                    restored = self.agent(method, seed=7)
                    restored.load_state_dict(saved, policy_only=policy_only)
                    torch.testing.assert_close(agent.policy(self.sequence), restored.policy(self.sequence))
                    self.assertEqual(len(restored.replay), 0 if policy_only else 2)
        with self.assertRaisesRegex(ValueError, "matching network_type"):
            self.agent("gru_quantum_q").load_state_dict(saved)

    def test_controller_records_each_method_with_real_action_schema(self):
        for method, features in (("gru_quantum_q", 0), ("qks_features", 32)):
            with self.subTest(method=method):
                cfg = config(method, "defense.features.include_parameters=false",
                             "defense.policy_mode=recurrent_dqn",
                             "defense.calibration.safety_shield=false")
                controller = HierarchicalDefenseController(cfg, {})
                phase = controller.start_round(1, None)
                decision = controller.observe_client(
                    0, {}, {}, {"activation_mean": .25}, phase, 0., 0., False, 1,
                )
                self.assertEqual(decision.policy_source, "recurrent_dqn")
                self.assertEqual(len(decision.quantum_features), features)
                self.assertEqual(len(decision.q_values), 5)
                self.assertTrue(np.isfinite(decision.q_values).all())
