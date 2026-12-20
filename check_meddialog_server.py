"""Capacity and compatibility check for the supplied seed-88 MedDialog experiment."""
import argparse
import copy
import csv
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback

from run_meddialog_seeds import GIB, available_ram, write_json
from src.splitfed.config import load_config


ROOT = Path(__file__).resolve().parent
YAML = ROOT / "configs/meddialog/meddialog_server_seed88.yaml"
RESULTS = ROOT / "outputs/meddialog/server_checks"
# Engineering margins for this 30 GiB host, not model requirements.
RAM_START, RAM_SPARE, VRAM_SPARE, DISK_START = 14, 4, 2, 5


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def settings(checkpoint=None, risk_network=None):
    overrides = []
    if checkpoint:
        path = Path(checkpoint).expanduser().resolve()
        overrides.append("defense.checkpoint_path=" + json.dumps(str(path)))
    if risk_network:
        overrides.append("defense.risk_agent.network_type=" + risk_network)
    return load_config(YAML, overrides)


def phases(cfg):
    from src.splitfed.defense import HierarchicalDefenseController

    controller = HierarchicalDefenseController(cfg, {})
    return [controller.start_round(i, None).value for i in range(1, cfg.training.global_rounds + 1)]


def verify_partitions(parts, cfg):
    n, count = cfg.federation.num_clients, cfg.federation.samples_per_client
    require(set(parts) == set(range(n)), "Client IDs do not match num_clients")
    require(all(len(v) == count for v in parts.values()), "An incomplete partition was found")
    ids = {index for v in parts.values() for index in v}
    require(ids == set(range(n * count)), "Training partitions overlap or omit examples")


def gpu_preflight(cfg):
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable. Check PyTorch and the NVIDIA driver on the server.")
    torch.cuda.set_device(0)
    require(torch.cuda.is_bf16_supported(), "BF16 is unavailable on cuda:0")
    x = torch.ones((64, 64), device="cuda:0", dtype=torch.bfloat16)
    require((x @ x).eq(64).all().item(), "CUDA BF16 result is invalid")
    require(cfg.training.use_bf16, "Expected BF16 enabled in the YAML")
    return {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "bf16": True, "free_vram_gib": torch.cuda.mem_get_info()[0] / GIB}


def verify_environment(cfg, folder):
    missing = []
    path = Path(cfg.defense.checkpoint_path)
    if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size == 0:
        missing.append(f"Missing or unreadable policy checkpoint: {path}. Use --checkpoint /path/to/checkpoint.pt")
    if available_ram() < RAM_START:
        missing.append(f"Available RAM below {RAM_START} GiB")
    if shutil.disk_usage(folder).free < DISK_START * GIB:
        missing.append(f"Less than {DISK_START} GiB free on the output disk")
    gpu = {}
    try:
        gpu = gpu_preflight(cfg)
    except Exception as exc:
        missing.append(str(exc))
    try:
        from src.splitfed.training.text_metrics import check_metric_resources
        check_metric_resources()
    except Exception as exc:
        missing.append(str(exc))
    require(not missing, "\n".join(missing))
    return gpu


def memory_reason(stage):
    if stage["min_available_ram_gib"] < RAM_SPARE:
        return f"RAM reserve fell below {RAM_SPARE} GiB"
    if stage["estimated_vram_spare_gib"] < VRAM_SPARE:
        return f"VRAM reserve fell below {VRAM_SPARE} GiB"
    if stage["min_disk_free_gib"] < 1:
        return "Less than 1 GiB disk reserve"
    return None


@contextmanager
def measure(folder, report, name):
    """Track peaks even if the trainer empties the CUDA cache between rounds."""
    import torch
    print(f"\n[START] {name}", flush=True)
    stage = {"name": name, "status": "RUNNING"}
    report["stages"].append(stage)
    write_json(folder / "report.json", report)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    stop = threading.Event()
    free_start = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
    minima = [available_ram(), shutil.disk_usage(folder).free / GIB, torch.cuda.mem_get_info()[0]]
    errors = []

    def sample():
        try:
            while not stop.wait(0.5):
                minima[0] = min(minima[0], available_ram())
                minima[1] = min(minima[1], shutil.disk_usage(folder).free / GIB)
                minima[2] = min(minima[2], torch.cuda.mem_get_info(0)[0])
        except Exception as exc:
            errors.append(str(exc))

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield stage
        torch.cuda.synchronize()
    finally:
        stop.set()
        monitor.join()
        peak = torch.cuda.max_memory_reserved()
        free_end = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
        stage.update(seconds=round(time.monotonic() - start, 3),
                     process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                     min_available_ram_gib=min(minima[0], available_ram()),
                     min_disk_free_gib=min(minima[1], shutil.disk_usage(folder).free / GIB),
                     peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                     peak_reserved_gib=peak / GIB,
                     estimated_vram_spare_gib=min(minima[2], min(free_start, free_end) - peak) / GIB)
    require(not errors, f"Resource monitoring failed: {errors}")
    reason = memory_reason(stage)
    # In full mode retain completed training, but never certify insufficient margins.
    if reason and report["mode"] != "full":
        raise RuntimeError(reason)
    stage["status"] = "MARGIN_LOW" if reason else "PASS"
    if reason:
        stage["warning"] = reason
    print(f"[{stage['status']}] {name} | RAM spare {stage['min_available_ram_gib']:.2f} GiB | "
          f"VRAM reserved {stage['peak_reserved_gib']:.2f} GiB | "
          f"estimated spare {stage['estimated_vram_spare_gib']:.2f} GiB", flush=True)
    write_json(folder / "report.json", report)


def prepare(cfg):
    from src.splitfed.data import (build_tokenizer, load_raw_data, make_client_partitions,
                                   tokenize_dataset, validate_tokenized_data)
    raw = load_raw_data(cfg)
    tok = build_tokenizer(cfg)
    data, labels, collate = tokenize_dataset(raw, cfg, tok)
    validate_tokenized_data(cfg, data, collate)
    parts = make_client_partitions(labels, cfg)
    verify_partitions(parts, cfg)
    for split, target in (("train", cfg.data.max_train_samples), ("validation", cfg.data.max_val_samples),
                          ("test", cfg.data.max_test_samples)):
        require(len(data[split]) == len(raw[split]) == target, f"Incomplete {split} split")
    return raw, tok, data, parts, collate


def prepare_trainer(cfg, inputs, full):
    from src.splitfed.training import SplitFedTrainer
    raw, tok, data, parts, collate = inputs
    cfg = copy.deepcopy(cfg)
    if not full:
        # Keep every client and the original batch size. Do not score the test split in a rehearsal.
        size = cfg.training.batch_size
        cfg.training.global_rounds = 3
        cfg.federation.samples_per_client = size
        cfg.data.max_val_samples = cfg.benchmark.max_samples = size
        cfg.benchmark.evaluate_test = False
        parts = {i: indices[:size] for i, indices in parts.items()}
        raw, data = raw.copy(), data.copy()
        for ds in (raw, data):
            ds["validation"] = ds["validation"].select(range(size))
    trainer = SplitFedTrainer(cfg, data, parts, collate, tok, raw_dataset=raw)
    agent = trainer.defense_controller.risk_agent
    require(agent is not None and agent.policy_loaded, "Risk policy was not restored")
    require(trainer.benchmark is not None, "Generation benchmark disabled")
    require(sum(trainer.attack_controller.group_for_client(i) is not None for i in parts) == 10,
            "Expected 10 assigned clients")
    return trainer


def check_history(folder, cfg):
    with (folder / "history.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    require([int(r["round"]) for r in rows] == list(range(1, cfg.training.global_rounds + 1)),
            "History is incomplete")
    require([r["phase"] for r in rows] == phases(cfg), "Recorded phase schedule is wrong")
    for row in rows:
        require(all(math.isfinite(float(row[k])) for k in ("train_loss", "val_loss", "perplexity", "metric")),
                "Non-finite training or validation metric")
        for scenario in ("healthy", "severity_flip"):
            for metric in ("asr", "token_asr"):
                value = float(row[f"backdoor_meddialog_trigger_{scenario}_{metric}"])
                require(0 <= value <= 1, f"Invalid {scenario} {metric}")
        require(float(row["pipeline_unique_clients"]) == cfg.federation.num_clients
                and float(row["pipeline_max_inflight"]) == cfg.training.pipeline_depth,
                "1F1B did not exercise all clients or the configured pipeline depth")
        require(row["server_update_mode"] == "gated_round"
                and float(row["defense_server_nonfinite_clients"]) == 0
                and float(row["defense_server_gradient_batches"]) == float(row["pipeline_microbatch_count"]),
                "Server gate missed gradients or found invalid gradients")
    for name in ("defense_trace.csv", "attack_trace.csv", "checkpoint.pt", "benchmark/best_adapters.pt"):
        require((folder / name).stat().st_size > 0, f"Missing or empty {name}")
    with (folder / "defense_trace.csv").open(encoding="utf-8-sig", newline="") as f:
        trace = csv.DictReader(f)
        qcols = [k for k in trace.fieldnames if k.startswith("qfeat_")]
        if cfg.defense.risk_agent.network_type == "quantum_features":
            require(qcols and any(all(math.isfinite(float(row[k])) for k in qcols) for row in trace),
                    "No finite quantum feature vector found in the defense trace")
    summary = json.loads((folder / "benchmark/summary.json").read_text())
    require("best_validation" in summary, "Missing best validation metrics")
    names = ["baseline_validation"] + [f"validation_round_{i:04d}" for i in range(1, len(rows) + 1)]
    if cfg.benchmark.evaluate_test:
        names += ["best_test", "baseline_test"]
    for name in names:
        path = folder / "benchmark" / f"{name}.predictions.jsonl"
        count = cfg.data.max_test_samples if name.endswith("_test") else cfg.benchmark.max_samples
        with path.open(encoding="utf-8") as f:
            require(sum(1 for line in f if "prediction" in json.loads(line)) == count, f"Incomplete {name}")
    return {"completed_rounds": len(rows), "quantum_feature_columns": len(qcols),
            "checkpoint_mib": (folder / "checkpoint.pt").stat().st_size / 2**20}


def max_decode(trainer):
    import torch
    from transformers.modeling_outputs import BaseModelOutput
    from src.splitfed.training.generation import SplitT5GenerationView
    cfg, rt = trainer.config, trainer.runtime
    b, steps = cfg.training.batch_size, cfg.benchmark.max_new_tokens
    ids = torch.full((b, cfg.data.sequence_length), 2, device=rt.device, dtype=torch.long)
    trainer.client.eval()
    trainer.server.eval()
    with torch.no_grad(), torch.autocast(rt.device.type, dtype=rt.amp_dtype, enabled=rt.amp_enabled):
        hidden, mask = trainer.client.forward_head(ids, torch.ones_like(ids))
        enc = trainer.server(hidden, mask)
        view = SplitT5GenerationView(trainer.client, trainer.server)
        result = view.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                               attention_mask=mask, num_beams=cfg.benchmark.num_beams,
                               min_new_tokens=steps, max_new_tokens=steps, do_sample=False,
                               early_stopping=True, length_penalty=1.0)
    require(tuple(result.shape) == (b, steps + 1), "Beam generation ended too soon")
    return {"beams": cfg.benchmark.num_beams, "generated_per_input": steps, "batch": b}


def max_pipeline(trainer, validation, round_id):
    """Stress real 1F1B code on non-adversarial clients, including a whole streaming window."""
    from datasets import Dataset
    from src.splitfed.defense.controller import ClientCluster
    from src.splitfed.training.server_gate import ServerGradientGate
    from src.splitfed.training.state import configure_trainability
    from src.splitfed.training.trainer import _make_optimizer

    cfg, controller = trainer.config, trainer.defense_controller
    depth = cfg.training.pipeline_depth
    clients = [i for i in trainer.partitions if trainer.attack_controller.group_for_client(i) is None][:depth]
    phase = controller.start_round(round_id, None)
    window = cfg.defense.streaming.window_batches
    size = cfg.training.batch_size * window
    inputs, targets = cfg.data.sequence_length, cfg.data.target_length
    trainer.dataset["train"] = Dataset.from_dict({
        "input_ids": [[2] * inputs] * size, "attention_mask": [[1] * inputs] * size,
        "labels": [[2] * targets] * size,
    })
    for i in clients:
        trainer.partitions[i] = list(range(size))
        controller.clients[i].cluster = ClientCluster.TRUSTED
        controller.clients[i].last_action = "allow"
    anchor = validation.select(range(cfg.defense.features.anchor_samples))
    loss = trainer._evaluate_state(trainer.global_state, anchor)["val_loss"]
    require(math.isfinite(loss), "Invalid anchor loss")
    configure_trainability(trainer.client, trainer.server, cfg)
    opt = _make_optimizer(trainer.server.parameters(), cfg)
    gate = trainer.server_gradient_gate = ServerGradientGate(trainer.server)
    _, updates, _, stats = trainer._train_round_parallel_1f1b(
        round_id, clients, phase, trainer.global_state, anchor, loss, True, opt)
    require(len(updates) == depth and stats["pipeline_microbatch_count"] == depth * window
            and stats["pipeline_max_inflight"] == depth
            and all(u.training_phase == phase.value and math.isfinite(u.loss) for u in updates),
            "Incomplete maximum-length window or nonfinite loss")
    # Deliberately exercise the admitted path even when the policy rejected all real clients.
    commit = gate.commit(opt, clients, [1] * depth, [0.] * depth, cfg.defense.aggregation,
                         cfg.training.grad_clip_norm)
    require(commit["defense_server_optimizer_steps"] == 1 and commit["defense_server_nonfinite_clients"] == 0,
            "Invalid server update during the synthetic window")
    return {"phase": phase.value, "batch": cfg.training.batch_size, "input_tokens": inputs,
            "target_tokens": targets, "anchor_examples": len(anchor), **stats}


def replay_probe(trainer):
    import numpy as np
    agent = trainer.defense_controller.risk_agent
    rng = np.random.default_rng(trainer.config.experiment.seed)
    seq = agent.encode_observation(rng.normal(size=(trainer.config.defense.features.history_length,
                                                   agent.input_size)).astype("float32"))
    action, q = agent.act(seq, explore=False)
    require(np.isfinite(q).all() and q.shape == (5,), "Invalid risk Q-vector")
    for _ in range(agent.config.replay_capacity):
        agent.remember(seq, action, 0.1, seq)
    while agent.decision_steps % agent.config.train_every:
        agent.act(seq, explore=False)
    before = agent.training_steps
    loss = agent.maybe_train()
    require(math.isfinite(loss) and agent.training_steps == before + 1, "RL optimizer did not run")
    return {"replay": len(agent.replay), "batch": agent.config.batch_size, "loss": float(loss)}


def host_stress(trainer):
    """Hold snapshots, Adam tensors, and pending server sums concurrently with aggregation."""
    from src.splitfed.training.state import state_part, robust_aggregate_states
    cfg, base = trainer.config, trainer.global_state
    n = cfg.federation.num_clients
    snapshots, updates, buffers = [], [], []
    for _ in range(n):
        require(available_ram() >= RAM_SPARE, "Insufficient RAM while allocating client buffers")
        snapshots.append({k: v.clone() for k, v in base.items()})
        updates.append({k: v.clone() for k, v in base.items()})
        buffers.extend([state_part(base, "server"), state_part(base, "client"), state_part(base, "client")])
    client = state_part(base, "client")
    gib = sum(v.numel() * v.element_size() for v in client.values()) * n / GIB
    require(available_ram() >= RAM_SPARE + 4 * gib, "Insufficient RAM for aggregation scratch space")
    _, info = robust_aggregate_states([state_part(s, "client") for s in updates],
                                      [1] * n, client, [0.] * n, cfg.defense.aggregation)
    require(len(info["weights"]) == n, "Aggregation lost clients")
    return {"client_states": len(snapshots), "client_adapter_mib": gib * 1024 / n}


def late_checkpoint(trainer, original, folder):
    """Scale trace lengths, never metrics. Use temporary files only for synthetic traces."""
    import torch
    rounds = original.training.global_rounds
    n = original.federation.num_clients
    batches = math.ceil(original.federation.samples_per_client / original.training.batch_size)
    windows = math.ceil(batches / original.defense.streaming.window_batches)

    def expand(trace, size):
        require(len(trace) > 0, "Missing trace for checkpoint stress test")
        return [dict(trace[i % len(trace)]) for i in range(size)]

    # Use shallow copies for scalar trace fields. The scratch trainer shares the live policy
    # and its now-full replay, but does not modify the rehearsal's saved checkpoints.
    scratch = copy.copy(trainer)
    scratch.defense_controller = copy.copy(trainer.defense_controller)
    scratch.pipeline_trace = expand(trainer.pipeline_trace, n * batches * rounds)
    scratch.attack_trace = expand(trainer.attack_trace, n * rounds)
    scratch.client_update_trace = expand(trainer.client_update_trace, n * rounds)
    scratch.defense_controller.trace = expand(trainer.defense_controller.trace, n * windows * rounds)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = scratch.save(tmp, include_plots=False) / "checkpoint.pt"
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        require(len(loaded["trainer_state"]["pipeline_trace"]) == n * batches * rounds
                and len(loaded["defense_state"]["trace"]) == n * windows * rounds
                and "replay" in loaded["defense_state"]["risk_agent"], "Checkpoint readback failed")
        return {"pipeline_rows": n * batches * rounds, "defense_rows": n * windows * rounds,
                "synthetic_checkpoint_mib": path.stat().st_size / 2**20}


def execute(cfg, folder, report, full):
    with measure(folder, report, "MedDialog + tokenizer + partitions") as s:
        inputs = prepare(cfg)
        s["splits"] = {k: len(v) for k, v in inputs[0].items()}
    with measure(folder, report, "Flan-T5 + strict policy_only + benchmark") as s:
        t = prepare_trainer(cfg, inputs, full)
        require(t.runtime.device.type == "cuda" and t.runtime.amp_enabled
                and t.defense_controller.risk_agent.device.type == "cuda", "Unexpected fallback from CUDA/BF16")
        s["risk_network"] = t.config.defense.risk_agent.network_type
    with measure(folder, report, "Full training" if full else "Rehearsal: 3 rounds, 100 clients, 1 batch/client") as s:
        t.run()
        output = t.save()
        s.update(check_history(output, t.config))
    if full:
        return
    for title, probe in [
        ("Max D", lambda: max_pipeline(t, inputs[2]["validation"], 1)),
        ("Max F", lambda: max_pipeline(t, inputs[2]["validation"], 3)),
        ("Beam search to max length", lambda: max_decode(t)),
        ("Replay and RL optimizer", lambda: replay_probe(t)),
        ("Synthetic late checkpoint write and read", lambda: late_checkpoint(t, cfg, folder)),
        ("Host aggregation with all clients", lambda: host_stress(t)),
    ]:
        with measure(folder, report, title) as s:
            s.update(probe())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Trusted policy checkpoint on this server")
    parser.add_argument("--risk-network", choices=("gru", "quantum_features"),
                        help="Explicit override only if the checkpoint uses a different architecture")
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Show the current host, project, Python, YAML and phase schedule")
    mode.add_argument("--check", action="store_true", help="Short rehearsal plus stress tests (default)")
    mode.add_argument("--full", action="store_true", help="Actually train all 20 rounds in a fresh directory")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    cfg = settings(args.checkpoint, args.risk_network)
    schedule = phases(cfg)
    plan = dict(hostname=socket.gethostname(), project_dir=str(ROOT), python=sys.executable,
                config_file=str(YAML), yaml_sha256=hashlib.sha256(YAML.read_bytes()).hexdigest(),
                seed=cfg.experiment.seed,
                risk_network=cfg.defense.risk_agent.network_type, checkpoint=cfg.defense.checkpoint_path,
                checkpoint_found=Path(cfg.defense.checkpoint_path).is_file(),
                rounds=len(schedule), detection_rounds=[i for i, p in enumerate(schedule, 1) if p == "D"])
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return 0
    mode_name = "full" if args.full else "check"
    root = args.output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"{mode_name}_", dir=root))
    print(f"Report: {folder / 'report.json'}", flush=True)
    cfg.paths.output_dir = str(folder / ("training" if args.full else "rehearsal"))
    write_json(folder / "requested.json", cfg.to_dict())
    report = dict(plan, mode=mode_name, status="RUNNING", stages=[], ram_before_gib=available_ram(),
                  min_ram_spare_gib=RAM_SPARE, min_vram_spare_gib=VRAM_SPARE)
    write_json(folder / "report.json", report)
    try:
        report.update(verify_environment(cfg, folder))
        execute(cfg, folder, report, args.full)
        report["status"] = ("MARGIN_LOW" if any(s.get("warning") for s in report["stages"])
                            else "FULL_PASS" if args.full else "CHECK_PASS")
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        if report["stages"] and report["stages"][-1]["status"] == "RUNNING":
            report["stages"][-1]["status"] = "FAIL"
        (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(report["error"], flush=True)
    finally:
        write_json(folder / "report.json", report)
    print(f"{report['status']} | {folder / 'report.json'}", flush=True)
    return 0 if report["status"] in ("FULL_PASS", "CHECK_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
