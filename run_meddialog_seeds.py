"""Launch isolated MedDialog experiments on one Linux CUDA server."""

import argparse
import csv
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from src.splitfed.config import load_config


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs" / "meddialog"
BASE = CONFIG_DIR / "temp_gatedef_t5_med_mtba.yaml"
OUTPUT = ROOT / "outputs" / "meddialog" / "temp_mtba_seeds"
NETWORKS = {"qvalue": "gru_quantum_q", "features": "qks_features", "classical": "gru"}
GIB = 1024 ** 3


def build_job(method, seed, output_root):
    """Only the risk architecture comes from a method-specific configuration."""
    network = NETWORKS[method]
    output = output_root.resolve() / method / f"seed_{seed}"
    overrides = [
        f"experiment.seed={seed}",
        f"experiment.name=meddialog_temp_{method}_{seed}",
        "paths.output_dir=" + json.dumps(str(output)),
        "defense.phase_agent.network_type=gru",
        f"defense.risk_agent.network_type={network}",
    ]
    if method != "classical":
        source = load_config(CONFIG_DIR / f"gatedef_t5_med_{network}.yaml")
        quantum = source.to_dict()["defense"]["risk_agent"]["quantum"]
        overrides.append("defense.risk_agent.quantum=" + json.dumps(quantum))
    cfg = load_config(BASE, overrides)
    if cfg.defense.checkpoint_path:
        raise ValueError("Keep the base checkpoint_path empty. Use --resume per seed.")
    if cfg.data.name != "MEDDIALOG" or cfg.model.name != "T5":
        raise ValueError("Expected MedDialog and T5 in the base YAML.")
    return cfg


def available_ram():
    """Limit Linux MemAvailable by any tighter cgroup v2 memory budget."""
    line = next(s for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith("MemAvailable:"))
    available = int(line.split()[1]) * 1024
    root = Path("/sys/fs/cgroup")
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        if not entry.startswith("0::"):
            continue
        group = root / entry[3:].lstrip("/")
        for parent in (group, *group.parents):
            if not parent.is_relative_to(root):
                break
            limit = parent / "memory.max"
            if limit.is_file():
                value = limit.read_text().strip()
                if value.isdigit():
                    spare = int(value) - int((parent / "memory.current").read_text())
                    available = min(available, max(0, spare))
    return available / GIB


def check_host(root, min_ram):
    existing = next(p for p in (root, *root.parents) if p.exists())
    free_disk = shutil.disk_usage(existing).free / GIB
    ram = available_ram()
    print(f"Available RAM {ram:.2f} GiB | disk {free_disk:.2f} GiB", flush=True)
    if ram < min_ram:
        raise RuntimeError(f"RAM below the configured reserve ({min_ram:g} GiB).")
    if free_disk < 1:
        raise RuntimeError("Less than 1 GiB free for the next run and its checkpoints.")


def probe_batch(cfg, device, amp):
    """Exercise the full-phase split model with maximum lengths, without an update."""
    import torch
    from src.splitfed.models import build_split_models
    from src.splitfed.training.evaluation import (
        client_forward, client_tail_forward, compute_loss, server_forward,
    )

    client, server = build_split_models(cfg, device)
    client.train()
    server.train()
    batch_size = cfg.training.batch_size
    batch = {
        "input_ids": torch.ones((batch_size, cfg.data.sequence_length), dtype=torch.long, device=device),
        "labels": torch.ones((batch_size, cfg.data.target_length), dtype=torch.long, device=device),
    }
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    # The other slots hold embeddings while a single encoder/decoder pair runs.
    with torch.no_grad():
        queue = [client_forward(client, batch, "T5") for _ in range(cfg.training.pipeline_depth)]
        # Reserve the moment tensors for one live client and one shared server.
        moments = [torch.zeros_like(p) for module in (client, server)
                   for p in module.parameters() if p.requires_grad for _ in range(2)]
    hidden, mask = queue[0]
    hidden = hidden.detach().requires_grad_(True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        encoded = server_forward(server, hidden, mask)
    remote = encoded.detach().requires_grad_(True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        logits = client_tail_forward(client, remote, mask, batch, "T5")
        loss = compute_loss(logits, batch, "T5")
    loss.backward()
    encoded.backward(remote.grad.detach())
    if not torch.isfinite(loss) or hidden.grad is None or not moments:
        raise RuntimeError("Split model failed the synthetic backward check.")


def probe_agent(cfg, device):
    import torch
    from src.splitfed.defense.rl import RecurrentDQNAgent

    settings = cfg.defense.risk_agent
    agent = RecurrentDQNAgent(89, 5, settings, cfg.experiment.seed + 1201,
                              syndrome_indices=tuple(range(5)))
    x = torch.randn(settings.batch_size, cfg.defense.features.history_length, 89, device=device)
    q = agent.policy(x)
    with torch.no_grad():
        target = agent.target(x)
    (q.square().mean()).backward()
    if q.shape != (settings.batch_size, 5) or not torch.isfinite(q).all() or not torch.isfinite(target).all():
        raise RuntimeError(f"Invalid Q values for {settings.network_type}.")
    print(f"Checked {settings.network_type}: {tuple(q.shape)}", flush=True)
    return agent


def check_cuda(configs, margin, report=None):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Run --check on the training server with the CUDA PyTorch environment.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    amp = configs[0].training.use_bf16 and torch.cuda.is_bf16_supported()
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"BF16 {amp} | VRAM free {free/GIB:.2f}/{total/GIB:.2f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    # Keep the tiny policies resident while probing T5. No optimizer.step or data loader.
    agents = [probe_agent(cfg, device) for cfg in configs]
    probe_batch(configs[0], device, amp)
    torch.cuda.synchronize()
    reserved = torch.cuda.max_memory_reserved() / GIB
    allocated = torch.cuda.max_memory_allocated() / GIB
    free_after = torch.cuda.mem_get_info()[0] / GIB
    headroom = min(free / GIB - reserved, free_after + torch.cuda.memory_reserved() / GIB - reserved)
    print(f"CUDA probe: {len(agents)} policies, peak allocated {allocated:.2f} GiB, "
          f"peak reserved {reserved:.2f} GiB, estimated headroom {headroom:.2f} GiB", flush=True)
    if report:
        write_json(report, {
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "bf16": amp, "vram_free_before_gib": free / GIB,
            "peak_allocated_gib": allocated, "peak_reserved_gib": reserved,
            "estimated_headroom_gib": headroom, "margin_gib": margin,
        })
    if headroom < margin:
        raise SystemExit(f"Estimated VRAM headroom is below {margin:g} GiB. No training started.")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def job_state(cfg, resume):
    output = Path(cfg.paths.output_dir)
    if not output.exists() or not any(output.iterdir()):
        return "new"
    planned = output / "planned.json"
    if not planned.is_file() or json.loads(planned.read_text()) != cfg.to_dict():
        raise RuntimeError(f"Different or unknown config in {output}. Choose a new --output-root.")
    if (output / "done.json").exists():
        if not all((output / name).is_file() for name in ("history.csv", "checkpoint.pt")):
            raise RuntimeError(f"Missing completed artifacts in {output}.")
        return "skip"
    if all(item.name in {"planned.json", "preflight.json"} for item in output.iterdir()):
        # A failed GPU check never launched train.py and can safely be retried.
        return "retry"
    if not resume:
        raise RuntimeError(f"Unfinished run in {output}. Add --resume or choose another --output-root.")
    if (output / "checkpoint.pt").is_file():
        return "resume"
    if (output / "history.csv").exists():
        raise RuntimeError(f"History exists without a checkpoint in {output}. Choose another --output-root.")
    return "retry"


def sample_memory(pid):
    """Process RSS high-water mark and sampled per-process VRAM, in MiB."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        rss = next(int(s.split()[1]) / 1024 for s in lines if s.startswith("VmHWM:"))
    except (OSError, StopIteration):
        rss = None
    gpu = None
    try:
        stats = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        for row in csv.reader(stats.splitlines()):
            if len(row) == 2 and row[0].strip() == str(pid):
                gpu = int(row[1])
                break
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return rss, gpu


def run_job(cfg, state, lock_fd, margin):
    output = Path(cfg.paths.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plan = output / "planned.json"
    if state == "new":
        write_json(plan, cfg.to_dict())
    if load_config(plan) != cfg:
        raise RuntimeError(f"Unexpected change when reloading {plan}.")

    # Each run may start hours later. Probe again, then release the CUDA context.
    probe = multiprocessing.get_context("spawn").Process(
        target=check_cuda, args=([cfg], margin, output / "preflight.json"),
    )
    probe.start()
    probe.join()
    if probe.exitcode != 0:
        raise RuntimeError(f"Server check failed before training {output}.")
    cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(plan)]
    if state == "resume":
        cmd.extend(["--override", "defense.checkpoint_path=" + json.dumps(str(output / "checkpoint.pt"))])

    print(f"{state.upper()} {output} | log: {output / 'train.log'}", flush=True)
    start = time.monotonic()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED=str(cfg.experiment.seed))
    with (output / "train.log").open("a", encoding="utf-8") as log, \
            (output / "memory.csv").open("a", newline="") as memory:
        log.write(f"\n--- {time.strftime('%F %T')} {state} ---\n")
        log.flush()
        writer = csv.writer(memory)
        if memory.tell() == 0:
            writer.writerow(["unix_time", "pid", "peak_rss_mib", "gpu_sample_mib", "ram_available_gib"])
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                              pass_fds=(lock_fd,)) as process:
            try:
                while process.poll() is None:
                    writer.writerow([int(time.time()), process.pid, *sample_memory(process.pid),
                                     round(available_ram(), 2)])
                    memory.flush()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
    if process.returncode:
        raise RuntimeError(f"Training exited with {process.returncode}. See {output / 'train.log'}.")
    with (output / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        rounds = [int(row["round"]) for row in csv.DictReader(handle)]
    if rounds != list(range(1, cfg.training.global_rounds + 1)) or not (output / "checkpoint.pt").is_file():
        raise RuntimeError(f"Incomplete history or checkpoint in {output}")
    write_json(output / "done.json", {"rounds": rounds[-1], "last_invocation_s": time.monotonic() - start})
    print(f"DONE {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Show resolved jobs without CUDA or training.")
    mode.add_argument("--check", action="store_true", help="Only check server memory and CUDA (default).")
    mode.add_argument("--run", action="store_true", help="Preflight and then run one process at a time.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--methods", choices=NETWORKS, nargs="+", default=["qvalue", "features"])
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", help="Continue partial runs using their own checkpoints.")
    parser.add_argument("--min-ram-gib", type=float, default=14.0)
    parser.add_argument("--vram-margin-gib", type=float, default=2.0)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate methods or seeds.")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if not (0 <= args.min_ram_gib < float("inf") and 0 <= args.vram_margin_gib < float("inf")):
        parser.error("Memory limits must be finite and nonnegative.")
    if args.resume and not args.run:
        parser.error("--resume requires --run.")
    root = args.output_root.expanduser().resolve()
    jobs = [build_job(method, seed, root) for seed in args.seeds for method in args.methods]
    first = jobs[0]
    print(f"{BASE.name} | {first.data.name}, rounds={first.training.global_rounds}, "
          f"batch={first.training.batch_size}, lr={first.training.learning_rate}, "
          f"phase={first.defense.phase_mode}, benchmark={first.benchmark.enabled}", flush=True)
    for cfg in jobs:
        print(f"{cfg.experiment.seed} {cfg.defense.risk_agent.network_type} -> {cfg.paths.output_dir}", flush=True)
    if args.plan:
        return
    if not args.run:
        check_host(root, args.min_ram_gib)
        check_cuda(jobs[:len(args.methods)], args.vram_margin_gib)
        return

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for cfg in jobs:
            state = job_state(cfg, args.resume)
            if state != "skip":
                pending.append((cfg, state))
        if not pending:
            print("All requested jobs already completed.")
            return
        for cfg, state in pending:
            check_host(root, args.min_ram_gib)
            run_job(cfg, state, lock.fileno(), args.vram_margin_gib)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Stopped: {exc}")
