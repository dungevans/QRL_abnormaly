"""Sweep checks without CUDA, real datasets, or training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_meddialog_seeds as sweep


class MedDialogSweepTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_only_architecture_and_identifiers_change(self):
        base = sweep.load_config(sweep.BASE)
        outputs = set()
        for seed in (42, 43, 44):
            for method, network in sweep.NETWORKS.items():
                cfg = sweep.build_job(method, seed, self.root)
                self.assertEqual(cfg.defense.risk_agent.network_type, network)
                self.assertEqual(cfg.defense.phase_agent.network_type, "gru")
                self.assertEqual(cfg.experiment.seed, seed)
                self.assertNotIn(cfg.paths.output_dir, outputs)
                outputs.add(cfg.paths.output_dir)
                cfg.experiment = base.experiment
                cfg.paths.output_dir = base.paths.output_dir
                cfg.defense.risk_agent.network_type = base.defense.risk_agent.network_type
                cfg.defense.risk_agent.quantum = base.defense.risk_agent.quantum
                self.assertEqual(cfg, base)

    def test_interrupted_or_unknown_directory(self):
        cfg = sweep.build_job("features", 42, self.root)
        out = Path(cfg.paths.output_dir)
        self.assertEqual(sweep.job_state(cfg, False), "new")
        out.mkdir(parents=True)
        sweep.write_json(out / "planned.json", cfg.to_dict())
        self.assertEqual(sweep.job_state(cfg, False), "retry")
        (out / "train.log").touch()
        self.assertEqual(sweep.job_state(cfg, True), "retry")
        (out / "checkpoint.pt").touch()
        self.assertEqual(sweep.job_state(cfg, True), "resume")
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            sweep.job_state(cfg, False)
        cfg.experiment.seed += 1
        with self.assertRaisesRegex(RuntimeError, "Different"):
            sweep.job_state(cfg, True)

    def test_serial_launch_outputs_and_resume(self):
        # A stand-in for train.py verifies the actual arguments passed to each child.
        (self.root / "train.py").write_text(
            'import json, sys\n'
            'from pathlib import Path\n'
            'plan = Path(sys.argv[2])\n'
            'cfg = json.loads(plan.read_text())\n'
            'out = Path(cfg["paths"]["output_dir"])\n'
            'assert out == plan.parent\n'
            'ckpt = out / "checkpoint.pt"\n'
            'if ckpt.exists():\n'
            '    assert json.loads(sys.argv[4].split("=", 1)[1]) == str(ckpt)\n'
            'ckpt.touch()\n'
            'print(cfg["defense"]["risk_agent"]["network_type"])\n'
            '(out / "history.csv").write_text("round\\n"+"".join(f"{n}\\n" for n in range(1,26)))\n'
        )
        jobs = [sweep.build_job(method, 42, self.root) for method in ("features", "qvalue")]
        with patch.object(sweep, "ROOT", self.root), patch.object(
            sweep.multiprocessing, "get_context"
        ) as context, patch.object(sweep, "sample_memory", return_value=(100, 200)), (
            self.root / "lock"
        ).open("a") as lock:
            context.return_value.Process.return_value.exitcode = 0
            for cfg in jobs:
                out = Path(cfg.paths.output_dir)
                sweep.run_job(cfg, "new", lock.fileno(), 2)
                self.assertEqual(sweep.job_state(cfg, False), "skip")
                self.assertIn(cfg.defense.risk_agent.network_type, (out / "train.log").read_text())
                self.assertEqual(json.loads((out / "done.json").read_text())["rounds"], 25)
                self.assertTrue((out / "memory.csv").exists())
            (out / "done.json").unlink()
            sweep.run_job(cfg, sweep.job_state(cfg, True), lock.fileno(), 2)
            self.assertEqual(sweep.job_state(cfg, True), "skip")

    def test_failed_probe_prevents_training(self):
        cfg = sweep.build_job("qvalue", 98, self.root)
        with patch.object(sweep.multiprocessing, "get_context") as context, patch.object(
            sweep.subprocess, "Popen"
        ) as train:
            context.return_value.Process.return_value.exitcode = 1
            with self.assertRaisesRegex(RuntimeError, "Server check failed"):
                sweep.run_job(cfg, "new", 0, 2)
            train.assert_not_called()
