"""Offline regression tests for the seed-88 compatibility and capacity checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import check_meddialog_server as check
from src.splitfed.config import load_config
from src.splitfed.defense import ClientCluster, HierarchicalDefenseController, TrainingPhase


class ServerTests(unittest.TestCase):
    def test_plan_reports_local_paths_without_training(self):
        with patch("sys.argv", ["check", "--plan"]), redirect_stdout(StringIO()) as output, \
                patch.object(check, "verify_environment") as preflight, patch.object(check, "execute") as run:
            self.assertEqual(check.main(), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["hostname"], check.socket.gethostname())
        self.assertEqual(Path(plan["project_dir"]), Path(check.__file__).resolve().parent)
        self.assertEqual(plan["python"], check.sys.executable)
        self.assertEqual(Path(plan["config_file"]), check.YAML)
        preflight.assert_not_called()
        run.assert_not_called()

    def test_supplied_yaml_and_checkpoint_path(self):
        cfg = check.settings()
        self.assertEqual((cfg.experiment.seed, cfg.training.global_rounds), (88, 20))
        self.assertEqual((cfg.training.batch_size, cfg.training.pipeline_depth), (4, 4))
        self.assertEqual((cfg.data.sequence_length, cfg.data.target_length), (512, 256))
        self.assertTrue(cfg.benchmark.enabled and cfg.benchmark.evaluate_test)
        self.assertEqual((cfg.benchmark.num_beams, cfg.benchmark.max_new_tokens), (4, 256))
        self.assertTrue(cfg.defense.strict_checkpoint)
        self.assertEqual(cfg.defense.checkpoint_mode, "policy_only")
        self.assertFalse(cfg.defense.load_model_state)
        self.assertEqual(cfg.defense.risk_agent.network_type, "quantum_features")
        fresh = check.settings("my policy.pt", "gru")
        self.assertEqual(fresh.defense.risk_agent.network_type, "gru")
        self.assertEqual(fresh.defense.checkpoint_path, str(Path("my policy.pt").resolve()))
        self.assertNotEqual(cfg.defense.checkpoint_path, fresh.defense.checkpoint_path)

    def test_schedule_and_quarantine(self):
        cfg = check.settings()
        self.assertEqual([i for i, phase in enumerate(check.phases(cfg), 1) if phase == "D"],
                         [1, 2, 6, 12, 18])
        ctl = HierarchicalDefenseController(cfg, {})
        phase = ctl.start_round(3, None)
        self.assertIs(phase, TrainingPhase.FULL)
        ctl.clients[0].last_action = "allow"
        ctl.clients[0].cluster = ClientCluster.TRUSTED
        self.assertIs(ctl.phase_for_client(0, phase), TrainingPhase.FULL)
        ctl.clients[0].cluster = ClientCluster.QUARANTINE
        self.assertIs(ctl.phase_for_client(0, phase), TrainingPhase.DETECTION)
        self.assertIsNone(ctl.phase_agent)
        self.assertEqual(ctl.round_metrics()["defense_phase_policy_source"], "fixed_schedule")

    def test_invalid_schedule_and_admission(self):
        for override in ("detection_round_every=0", "initial_detection_rounds=-1",
                         "detection_round_every=true", "force_phase=F", "server_update_mode=online"):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_config(check.YAML, ["defense." + override])

    def test_missing_checkpoint_never_launches_training(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(check, "gpu_preflight", return_value={}), \
                patch("src.splitfed.training.text_metrics.check_metric_resources"), \
                patch.object(check, "execute") as execute, redirect_stdout(StringIO()), \
                patch("sys.argv", ["check", "--output-root", tmp, "--checkpoint", str(Path(tmp) / "none.pt")]):
            self.assertEqual(check.main(), 1)
            execute.assert_not_called()
            report = json.loads(next(Path(tmp).glob("*/report.json")).read_text())
            self.assertEqual(report["status"], "FAIL")
            self.assertIn("Missing or unreadable", report["error"])

    def test_100_disjoint_partitions(self):
        cfg = check.settings()
        parts = {i: list(range(i * 120, (i + 1) * 120)) for i in range(100)}
        check.verify_partitions(parts, cfg)
        parts[99][-1] = parts[0][0]
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            check.verify_partitions(parts, cfg)

    def test_guard_margins(self):
        values = dict(min_available_ram_gib=4, estimated_vram_spare_gib=2, min_disk_free_gib=1)
        self.assertIsNone(check.memory_reason(values))
        for k in values:
            self.assertIsNotNone(check.memory_reason({**values, k: values[k] - 0.01}))

    def test_peak_held_until_end_of_stage(self):
        gib = check.GIB
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch.object(check, "available_ram", return_value=20), \
                patch.object(check.shutil, "disk_usage", return_value=check.shutil.disk_usage(tmp)), \
                patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"), \
                patch.object(torch.cuda, "memory_reserved", return_value=0), \
                patch.object(torch.cuda, "mem_get_info", return_value=(15 * gib, 16 * gib)), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=14 * gib), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=13 * gib):
            report = dict(stages=[], mode="check")
            with self.assertRaisesRegex(RuntimeError, "VRAM reserve"):
                with check.measure(Path(tmp), report, "peak"):
                    pass
            self.assertEqual(report["stages"][0]["estimated_vram_spare_gib"], 1)

    def test_rejects_truncated_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "history.csv").write_text("round,phase\n1,D\n2,D\n")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                check.check_history(Path(tmp), check.settings())


if __name__ == "__main__":
    unittest.main()
