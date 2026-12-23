"""
common/engine.py

Shared training loop used by both main.py (IID) and noniidmain.py (non-IID).

This module owns two separate concerns that are easy to conflate but must
stay decoupled:

    1. THE TRAINING ALGORITHM — local steps, aggregation (plain / weighted
       FedAvg-style / FedProx-proximal), variance-adaptive K, evaluation.
       This is byte-for-byte the same math as before; only the logging
       layer around it changed in this revision.

    2. LOGGING/INSTRUMENTATION — per-iteration phase timing (data loading /
       forward / backward / optimizer / synchronization), the live
       dashboard, and continuous CSV telemetry (common/csv_logger.py). None
       of this can alter a single floating-point value the algorithm
       produces; if a logging call raised, that would be a bug, so all
       logging is defensive (never lets an exception from telemetry
       propagate into the training loop).

Backward compatibility: `run_training()` returns the same `log_data` /
`sync_history` / `global_model` / `comm_rounds` shape main.py and
noniidmain.py already expect, so their original CSV/checkpoint writes are
completely unaffected. The new telemetry (iteration_metrics.csv,
epoch_metrics.csv, experiment_summary.csv) is purely additive.
"""

import copy
import datetime
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from common.data import get_dataloaders
from common.models import build_model
from common.methods import resolve_k_init, is_weighted, prox_mu, aggregation_kind, is_scheduled, adacomm_params
from common.timing import RunTimer
from common.csv_logger import iteration_logger, epoch_logger, experiment_logger, flush_all
from common.dashboard import Dashboard
from common.robust_io import log_failure

BATCH_SIZE_PER_WORKER = 128
EPOCHS = 100
BASE_LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4


class TrainingDivergedError(RuntimeError):
    """Raised when NaN/Inf is detected in the loss or a gradient during a
    single experiment. Stops ONLY that experiment (caught by the existing
    try/except in run_training, which logs status='failed' and re-raises so
    the calling script exits non-zero) — it does not change any numerical
    behavior of the algorithm itself when the run does NOT diverge."""
    pass


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- Aggregation primitives -------------------------------------------------

def compute_global_average(worker_models, global_model, weights=None, sync_buffers=False):
    """Unweighted branch is bit-identical to the original project's
    `sum(worker_params) / NUM_WORKERS` — required for backward compatibility
    of every pre-existing method (sgd, local_K, adalocalsgd)."""
    with torch.no_grad():
        if weights is None:
            n = len(worker_models)
            for gp, *wps in zip(global_model.parameters(), *[wm.parameters() for wm in worker_models]):
                gp.copy_(sum(wps) / n)
            if sync_buffers:
                for gb, *wbs in zip(global_model.buffers(), *[wm.buffers() for wm in worker_models]):
                    gb.copy_(sum(wbs) / n)
        else:
            for gp, *wps in zip(global_model.parameters(), *[wm.parameters() for wm in worker_models]):
                gp.copy_(sum(w * wp for w, wp in zip(weights, wps)))
            if sync_buffers:
                for gb, *wbs in zip(global_model.buffers(), *[wm.buffers() for wm in worker_models]):
                    gb.copy_(sum(w * wb for w, wb in zip(weights, wbs)))


def calculate_variance(worker_models, global_model):
    variance = 0.0
    total_params = 0
    with torch.no_grad():
        for gp, *wps in zip(global_model.parameters(), *[wm.parameters() for wm in worker_models]):
            total_params += gp.numel()
            for wp in wps:
                variance += torch.sum((wp - gp) ** 2).item()
    return variance / (len(worker_models) * total_params)


def broadcast_global_model(worker_models, global_model, sync_buffers=False):
    with torch.no_grad():
        for gp, *wps in zip(global_model.parameters(), *[wm.parameters() for wm in worker_models]):
            for wp in wps:
                wp.copy_(gp)
        if sync_buffers:
            for gb, *wbs in zip(global_model.buffers(), *[wm.buffers() for wm in worker_models]):
                for wb in wbs:
                    wb.copy_(gb)


def compute_fednova_average(worker_models, global_model, round_start_params, worker_steps,
                             weights=None, sync_buffers=False):
    """FedNova (Wang et al., 2020): normalized averaging that rescales each
    client's accumulated update by its own local step count tau_i before
    combining, so clients that took more local steps don't implicitly
    dominate the update direction the way plain/weighted FedAvg allows.

    Reduces exactly to compute_global_average(..., weights=weights) when
    every worker_steps[i] is equal — a known property of FedNova, not an
    approximation. Buffers (BatchNorm running stats) are synchronized with
    the same plain/weighted mean used elsewhere, since the normalization
    only applies to the optimization trajectory.
    """
    n = len(worker_models)
    p = weights if weights is not None else [1.0 / n] * n
    total_steps = sum(worker_steps)
    if total_steps == 0:
        return  # no local steps were taken this round (shouldn't normally happen)

    tau_eff = sum(p[i] * max(worker_steps[i], 1) for i in range(n))
    with torch.no_grad():
        for rp, gp, *wps in zip(round_start_params, global_model.parameters(),
                                 *[wm.parameters() for wm in worker_models]):
            delta = sum(p[i] * (rp - wps[i]) / max(worker_steps[i], 1) for i in range(n))
            gp.copy_(rp - tau_eff * delta)

        if sync_buffers:
            for gb, *wbs in zip(global_model.buffers(), *[wm.buffers() for wm in worker_models]):
                gb.copy_(sum(w * wb for w, wb in zip(p, wbs)))


def init_scaffold_state(global_model, num_workers):
    """c_global: one control-variate tensor per parameter, shared.
    c_local: one independent set per worker. Both start at zero and persist
    for the entire run (only updated, never reset, at each sync round) —
    exactly the Option-II client update from the SCAFFOLD paper."""
    c_global = [torch.zeros_like(p) for p in global_model.parameters()]
    c_local = [[torch.zeros_like(p) for p in global_model.parameters()] for _ in range(num_workers)]
    return c_global, c_local


def apply_scaffold_correction(worker_model, c_global, c_local_i):
    """Adds (c_global - c_local_i) to each parameter's gradient in place,
    right after loss.backward() and before optimizer.step(). This is the
    local gradient correction that counteracts client drift."""
    with torch.no_grad():
        for p, cg, ci in zip(worker_model.parameters(), c_global, c_local_i):
            if p.grad is not None:
                p.grad.add_(cg - ci)


def update_scaffold_controls(worker_models, round_start_params, worker_steps, lrs, c_global, c_local):
    """Option-II control variate update, run once per sync round after local
    steps finish but before the worker models are overwritten by broadcast."""
    n = len(worker_models)
    with torch.no_grad():
        deltas = []
        for i in range(n):
            tau_i = max(worker_steps[i], 1)
            lr_i = lrs[i]
            worker_deltas = []
            for j, (rp, wp) in enumerate(zip(round_start_params, worker_models[i].parameters())):
                new_ci = c_local[i][j] - c_global[j] + (rp - wp) / (tau_i * lr_i)
                worker_deltas.append(new_ci - c_local[i][j])
                c_local[i][j] = new_ci
            deltas.append(worker_deltas)

        num_params = len(c_global)
        for j in range(num_params):
            c_global[j] += sum(deltas[i][j] for i in range(n)) / n


def adacomm_k_schedule(epoch, K_min, K_max, growth_factor=2.0, epoch_step=15):
    """ADACOMM (Wang & Joshi, 2019): communication interval grows on a
    fixed, deterministic schedule — doubling (by default) every
    `epoch_step` epochs, capped at K_max — independent of any measured
    gradient/parameter-drift variance. That variance-independence is the
    entire point of contrasting it with adalocalsgd."""
    K = K_min * (growth_factor ** (epoch // epoch_step))
    return int(max(K_min, min(K_max, round(K))))





def snapshot_params(model):
    return [p.detach().clone() for p in model.parameters()]


def proximal_term(local_model, ref_params, mu):
    if mu == 0.0:
        return 0.0
    prox = 0.0
    for lp, rp in zip(local_model.parameters(), ref_params):
        prox = prox + torch.sum((lp - rp) ** 2)
    return (mu / 2.0) * prox


def evaluate(model, test_loader, criterion, device):
    model.eval()
    test_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return test_loss / len(test_loader), 100.0 * correct / total


def output_tag(args):
    """Empty string for the original default combo (cifar10/resnet18/4 workers)
    on a pre-existing method, so existing filenames/commands are untouched.
    Every other combo (including the new fedavg/fedprox methods) gets a
    disambiguating suffix so results never collide with or overwrite prior
    output."""
    is_new_method = args.method in ("fedavg", "fedprox", "scaffold", "fednova", "adacomm")
    if (args.dataset == "cifar10" and args.model == "resnet18"
            and args.workers == 4 and not is_new_method):
        return ""
    return f"_{args.dataset}_{args.model}_w{args.workers}"


def _param_count(model):
    return sum(p.numel() for p in model.parameters())


def _grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().float().norm(2).item() ** 2
    return total ** 0.5


def _weight_norm(model):
    total = 0.0
    for p in model.parameters():
        total += p.detach().float().norm(2).item() ** 2
    return total ** 0.5


def _safe_log(logger, row):
    """Telemetry must never crash or interrupt training."""
    try:
        logger.log(row)
    except Exception as e:
        print(f"[engine] WARNING: telemetry log failed: {e}")


def run_training(args, partition, device=None, dashboard=None, pipeline_ctx=None, experiment_index=1, experiment_total=1):
    """partition: 'iid' or 'noniid'. Returns a dict with everything the
    calling script (main.py / noniidmain.py) needs to write its outputs."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sync_buffers = (partition == "noniid")
    distribution_label = "Non-IID" if partition == "noniid" else "IID"
    experiment_id = f"{args.dataset}_{args.model}_{args.method}_{distribution_label}_seed{args.seed}"
    args._distribution_label = distribution_label  # consumed by common/metadata.py

    set_seed(args.seed)

    worker_loaders, test_loader, num_classes = get_dataloaders(
        dataset=args.dataset, workers=args.workers, partition=partition,
        batch_size=BATCH_SIZE_PER_WORKER, dirichlet_alpha=0.5,
    )
    worker_sizes = [len(loader.dataset) for loader in worker_loaders]
    total_size = sum(worker_sizes)
    fedavg_weights = [s / total_size for s in worker_sizes] if is_weighted(args.method) else None
    mu = prox_mu(args.method, override=getattr(args, "fedprox_mu", None))
    agg_kind = aggregation_kind(args.method)  # 'plain' | 'weighted' | 'scaffold' | 'fednova'
    scheduled_k = is_scheduled(args.method) and args.method == "adacomm"
    adacomm_growth, adacomm_step = adacomm_params(args.method)

    global_model = build_model(args.model, num_classes).to(device)
    worker_models = [copy.deepcopy(global_model).to(device) for _ in range(args.workers)]
    param_count = _param_count(global_model)
    param_bytes = param_count * 4  # fp32

    optimizers = [optim.SGD(wm.parameters(), lr=BASE_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
                  for wm in worker_models]
    if args.scheduler == "cosine":
        schedulers = [optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS) for opt in optimizers]
    else:
        schedulers = [optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.1) for opt in optimizers]
    criterion = nn.CrossEntropyLoss()

    K = args.K_init
    steps_since_last_sync = 0
    comm_rounds = 0
    sync_count = 0
    total_sync_time = 0.0
    V_ref = None
    global_ref = snapshot_params(global_model) if mu > 0.0 else None

    # SCAFFOLD / FedNova need to know each worker's local step count and the
    # global params at the start of the round; SCAFFOLD additionally keeps
    # persistent per-worker control variates across the whole run.
    needs_round_tracking = agg_kind in ("scaffold", "fednova")
    worker_local_steps = [0] * args.workers
    round_start_params = snapshot_params(global_model) if needs_round_tracking else None
    if agg_kind == "scaffold":
        c_global, c_local = init_scaffold_state(global_model, args.workers)
    else:
        c_global, c_local = None, None

    log_data = []
    sync_history = []

    timer = RunTimer() if args.timing else None
    if timer:
        timer.start_run()

    it_logger = iteration_logger()
    ep_logger = epoch_logger()
    exp_logger = experiment_logger()

    dash = dashboard if dashboard is not None else Dashboard(pipeline_ctx=pipeline_ctx or {
        "experiment_index": experiment_index, "experiment_total": experiment_total,
    })

    num_batches = (len(worker_loaders[0]) if partition == "iid"
                   else max(len(l) for l in worker_loaders))
    global_iter_total = EPOCHS * num_batches

    best_acc, best_epoch = -1.0, -1
    total_images_processed = 0
    global_iter = 0
    total_bytes_sent = 0
    total_bytes_received = 0
    epoch_gpu_util, epoch_cpu_pct, epoch_ram_gb, epoch_gpu_mem_peak = [], [], [], 0.0

    experiment_start = time.perf_counter()
    training_start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    status = "success"

    try:
        for epoch in range(EPOCHS):
            if timer:
                timer.start_epoch()
                timer.start_train()
            epoch_start = time.perf_counter()

            if scheduled_k:
                K = adacomm_k_schedule(epoch, args.K_min, args.K_max, adacomm_growth, adacomm_step)

            for wm in worker_models:
                wm.train()

            epoch_loss = 0.0
            iters = [iter(loader) for loader in worker_loaders]

            for batch_idx in range(num_batches):
                iter_start = time.perf_counter()
                batch_loss = 0.0
                data_time = fwd_time = bwd_time = optim_time = 0.0
                last_grad_norm = last_weight_norm = None

                for i in range(args.workers):
                    t0 = time.perf_counter()
                    try:
                        inputs, targets = next(iters[i])
                    except StopIteration:
                        continue
                    data_time += time.perf_counter() - t0

                    inputs, targets = inputs.to(device), targets.to(device)
                    optimizers[i].zero_grad()

                    t0 = time.perf_counter()
                    outputs = worker_models[i](inputs)
                    loss = criterion(outputs, targets)
                    if mu > 0.0 and global_ref is not None:
                        loss = loss + proximal_term(worker_models[i], global_ref, mu)
                    fwd_time += time.perf_counter() - t0

                    if not torch.isfinite(loss):
                        raise TrainingDivergedError(
                            f"Non-finite loss ({loss.item()!r}) detected for worker {i} "
                            f"at epoch {epoch + 1}, batch {batch_idx + 1}, method={args.method}."
                        )

                    t0 = time.perf_counter()
                    loss.backward()
                    bwd_time += time.perf_counter() - t0

                    if i == 0:
                        last_grad_norm = _grad_norm(worker_models[i])
                        if last_grad_norm is not None and not math.isfinite(last_grad_norm):
                            raise TrainingDivergedError(
                                f"Non-finite gradient norm ({last_grad_norm!r}) detected for worker {i} "
                                f"at epoch {epoch + 1}, batch {batch_idx + 1}, method={args.method}."
                            )

                    if agg_kind == "scaffold":
                        apply_scaffold_correction(worker_models[i], c_global, c_local[i])

                    t0 = time.perf_counter()
                    optimizers[i].step()
                    optim_time += time.perf_counter() - t0

                    if i == 0:
                        last_weight_norm = _weight_norm(worker_models[i])

                    batch_loss += loss.item()
                    worker_local_steps[i] += 1

                epoch_loss += batch_loss / args.workers
                steps_since_last_sync += 1
                global_iter += 1
                total_images_processed += BATCH_SIZE_PER_WORKER * args.workers

                sync_time = 0.0
                if steps_since_last_sync >= K:
                    if timer:
                        timer.end_train()
                        timer.start_sync()
                    sync_t0 = time.perf_counter()

                    if agg_kind == "fednova":
                        compute_fednova_average(worker_models, global_model, round_start_params,
                                                 worker_local_steps, weights=fedavg_weights,
                                                 sync_buffers=sync_buffers)
                    else:
                        # 'plain', 'weighted', and 'scaffold' all use the same
                        # model-averaging rule — SCAFFOLD's distinctiveness is
                        # the gradient correction applied during local steps,
                        # not a different aggregation formula.
                        compute_global_average(worker_models, global_model,
                                                weights=fedavg_weights, sync_buffers=sync_buffers)

                    if args.method == "adalocalsgd":
                        variance = calculate_variance(worker_models, global_model)
                        if V_ref is None:
                            V_ref = variance
                        ratio = V_ref / (variance + 1e-8)
                        calculated_K = round(args.K_min * math.sqrt(ratio))
                        K = max(args.K_min, min(calculated_K, args.K_max))
                        sync_history.append({
                            "epoch": epoch + 1, "comm_round": comm_rounds,
                            "variance": variance, "K": K,
                        })
                    elif scheduled_k:
                        sync_history.append({
                            "epoch": epoch + 1, "comm_round": comm_rounds,
                            "variance": None, "K": K,
                        })

                    if agg_kind == "scaffold":
                        lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
                        update_scaffold_controls(worker_models, round_start_params,
                                                  worker_local_steps, lrs, c_global, c_local)

                    broadcast_global_model(worker_models, global_model, sync_buffers=sync_buffers)

                    if mu > 0.0:
                        global_ref = snapshot_params(global_model)
                    if needs_round_tracking:
                        round_start_params = snapshot_params(global_model)
                        worker_local_steps = [0] * args.workers

                    comm_rounds += 1
                    sync_count += 1
                    steps_since_last_sync = 0
                    total_bytes_sent += args.workers * param_bytes
                    total_bytes_received += args.workers * param_bytes

                    sync_time = time.perf_counter() - sync_t0
                    total_sync_time += sync_time

                    if timer:
                        timer.end_sync()
                        timer.start_train()

                iter_time = time.perf_counter() - iter_start
                dash.iter_stats.add(iter_time)

                current_lr = optimizers[0].param_groups[0]["lr"]
                images_per_sec = (BATCH_SIZE_PER_WORKER * args.workers) / iter_time if iter_time > 0 else 0.0
                batches_per_sec = 1.0 / iter_time if iter_time > 0 else 0.0
                comm_saved_pct = (1.0 - comm_rounds / global_iter) * 100.0 if global_iter else 0.0

                hw = dash._hw()
                if hw.get("gpu_util_pct") is not None:
                    epoch_gpu_util.append(hw["gpu_util_pct"])
                if hw.get("cpu_pct") is not None:
                    epoch_cpu_pct.append(hw["cpu_pct"])
                if hw.get("ram_used_gb") is not None:
                    epoch_ram_gb.append(hw["ram_used_gb"])
                if hw.get("gpu_mem_used_mb") is not None:
                    epoch_gpu_mem_peak = max(epoch_gpu_mem_peak, hw["gpu_mem_used_mb"])

                _safe_log(it_logger, {
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "wall_clock_time_sec": time.perf_counter() - experiment_start,
                    "experiment_id": experiment_id,
                    "dataset": args.dataset, "model": args.model, "method": args.method,
                    "distribution": distribution_label, "seed": args.seed, "workers": args.workers,
                    "train_loss": batch_loss / args.workers,
                    "learning_rate": current_lr,
                    "gradient_norm": last_grad_norm, "weight_norm": last_weight_norm,
                    "data_loading_time_sec": data_time, "forward_time_sec": fwd_time,
                    "backward_time_sec": bwd_time, "optimizer_time_sec": optim_time,
                    "sync_time_sec": sync_time, "iteration_time_sec": iter_time,
                    "avg_iteration_time_sec": dash.iter_stats.avg,
                    "images_per_sec": images_per_sec, "batches_per_sec": batches_per_sec,
                    "gpu_util_pct": hw.get("gpu_util_pct"), "gpu_mem_used_mb": hw.get("gpu_mem_used_mb"),
                    "cpu_pct": hw.get("cpu_pct"), "ram_used_gb": hw.get("ram_used_gb"),
                    "comm_round": comm_rounds,
                    "bytes_sent": total_bytes_sent, "bytes_received": total_bytes_received,
                })

                dash.render_iteration(
                    run_ctx={
                        "experiment_id": experiment_id, "workers": args.workers,
                        "dataset": args.dataset, "model": args.model,
                        "distribution": distribution_label, "seed": args.seed,
                        "data_time_ms": data_time * 1000, "fwd_time_ms": fwd_time * 1000,
                        "bwd_time_ms": bwd_time * 1000, "optim_time_ms": optim_time * 1000,
                        "sync_time_ms": sync_time * 1000,
                        "epoch_elapsed_sec": time.perf_counter() - epoch_start,
                        "last_epoch_time_sec": dash.epoch_stats._recent[-1] if dash.epoch_stats.count else 0.0,
                        "experiment_elapsed_sec": time.perf_counter() - experiment_start,
                    },
                    epoch=epoch + 1, epochs_total=EPOCHS, batch=batch_idx + 1, batches_total=num_batches,
                    global_iter=global_iter, global_iter_total=global_iter_total,
                    train_loss=batch_loss / args.workers, lr=current_lr,
                    phase_times={"iteration_time_sec": iter_time},
                    comm_ctx={"method": args.method, "K": K, "comm_round": comm_rounds,
                              "comm_saved_pct": comm_saved_pct},
                )

            if timer:
                timer.end_train()

            for sched in schedulers:
                sched.step()
            current_lr = schedulers[0].get_last_lr()[0]

            if timer:
                timer.start_val()

            if partition == "noniid":
                if agg_kind == "fednova" and sum(worker_local_steps) > 0:
                    compute_fednova_average(worker_models, global_model, round_start_params,
                                             worker_local_steps, weights=fedavg_weights, sync_buffers=True)
                else:
                    compute_global_average(worker_models, global_model, weights=fedavg_weights, sync_buffers=True)
                eval_model = global_model
            else:
                eval_model = worker_models[0]

            test_loss, test_acc = evaluate(eval_model, test_loader, criterion, device)

            if timer:
                timer.end_val()
                timer.end_epoch()

            epoch_time = time.perf_counter() - epoch_start
            dash.epoch_stats.add(epoch_time)

            if test_acc > best_acc:
                best_acc, best_epoch = test_acc, epoch + 1

            print(
                f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {epoch_loss/num_batches:.4f} | "
                f"Val Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% (best {best_acc:.2f}% @ {best_epoch}) | "
                f"LR: {current_lr:.5f} | Comm Rounds: {comm_rounds} | Sync Interval K: {K} | "
                f"Epoch Time: {epoch_time:.1f}s | Avg Epoch: {dash.epoch_stats.avg:.1f}s"
            )

            log_data.append({
                "epoch": epoch + 1,
                "train_loss": epoch_loss / num_batches,
                "test_acc": test_acc,
                "comm_rounds": comm_rounds,
                "adaptive_K": K,
            })

            _safe_log(ep_logger, {
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "experiment_id": experiment_id,
                "dataset": args.dataset, "model": args.model, "method": args.method,
                "distribution": distribution_label, "seed": args.seed, "workers": args.workers,
                "epoch": epoch + 1, "train_loss": epoch_loss / num_batches,
                "val_loss": test_loss, "test_acc": test_acc, "learning_rate": current_lr,
                "epoch_time_sec": epoch_time, "avg_epoch_time_sec": dash.epoch_stats.avg,
                "fastest_epoch_sec": dash.epoch_stats.fastest, "slowest_epoch_sec": dash.epoch_stats.slowest,
                "comm_rounds": comm_rounds, "sync_count": sync_count,
                "best_accuracy": best_acc, "best_epoch": best_epoch,
                "wall_clock_time_sec": time.perf_counter() - experiment_start,
                "gpu_mem_peak_mb": epoch_gpu_mem_peak or None,
                "gpu_util_avg_pct": (sum(epoch_gpu_util) / len(epoch_gpu_util)) if epoch_gpu_util else None,
                "cpu_util_avg_pct": (sum(epoch_cpu_pct) / len(epoch_cpu_pct)) if epoch_cpu_pct else None,
                "ram_util_avg_gb": (sum(epoch_ram_gb) / len(epoch_ram_gb)) if epoch_ram_gb else None,
            })
            epoch_gpu_util, epoch_cpu_pct, epoch_ram_gb = [], [], []

    except (Exception, KeyboardInterrupt) as e:
        status = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        # Never silently disappear: always log experiment id, method,
        # dataset, seed, and the full traceback, whether this experiment
        # crashed, diverged (NaN/Inf), or was interrupted. This never
        # suppresses the error — it is still re-raised below.
        log_failure(
            experiment_id=experiment_id, method=args.method, dataset=args.dataset,
            seed=args.seed, status=status, reason=str(e), exc=e,
        )
        experiment_elapsed = time.perf_counter() - experiment_start
        final_hw = dash._hw()
        _safe_log(exp_logger, {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "experiment_id": experiment_id,
            "dataset": args.dataset, "model": args.model, "method": args.method,
            "distribution": distribution_label, "seed": args.seed, "workers": args.workers,
            "final_accuracy": log_data[-1]["test_acc"] if log_data else None,
            "best_accuracy": best_acc if best_acc >= 0 else None, "best_epoch": best_epoch if best_epoch > 0 else None,
            "final_train_loss": log_data[-1]["train_loss"] if log_data else None,
            "final_val_loss": None,
            "total_epochs": len(log_data), "total_iterations": global_iter,
            "total_comm_rounds": comm_rounds, "total_syncs": sync_count,
            "comm_saved_pct": (1.0 - comm_rounds / global_iter) * 100.0 if global_iter else None,
            "total_wall_clock_sec": experiment_elapsed,
            "avg_epoch_time_sec": dash.epoch_stats.avg or None,
            "avg_iteration_time_sec": dash.iter_stats.avg or None,
            "fastest_iteration_sec": dash.iter_stats.fastest, "slowest_iteration_sec": dash.iter_stats.slowest,
            "fastest_epoch_sec": dash.epoch_stats.fastest, "slowest_epoch_sec": dash.epoch_stats.slowest,
            "total_images_processed": total_images_processed,
            "avg_images_per_sec": (total_images_processed / experiment_elapsed) if experiment_elapsed > 0 else None,
            "peak_gpu_mem_mb": final_hw.get("gpu_mem_used_mb"),
            "avg_gpu_util_pct": final_hw.get("gpu_util_pct"),
            "avg_cpu_pct": final_hw.get("cpu_pct"), "avg_ram_gb": final_hw.get("ram_used_gb"),
            "total_sync_time_sec": total_sync_time,
            "checkpoint_path": None,
            "random_seed": args.seed, "status": status,
        })
        flush_all()
        dash.finalize()
        raise
    finally:
        dash.finalize()
        flush_all()  # always persist iteration/epoch rows collected so far, even mid-epoch

    experiment_elapsed = time.perf_counter() - experiment_start
    final_hw = dash._hw()
    experiment_summary_row = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "dataset": args.dataset, "model": args.model, "method": args.method,
        "distribution": distribution_label, "seed": args.seed, "workers": args.workers,
        "final_accuracy": log_data[-1]["test_acc"] if log_data else None,
        "best_accuracy": best_acc if best_acc >= 0 else None, "best_epoch": best_epoch if best_epoch > 0 else None,
        "final_train_loss": log_data[-1]["train_loss"] if log_data else None,
        "final_val_loss": None,
        "total_epochs": len(log_data), "total_iterations": global_iter,
        "total_comm_rounds": comm_rounds, "total_syncs": sync_count,
        "comm_saved_pct": (1.0 - comm_rounds / global_iter) * 100.0 if global_iter else None,
        "total_wall_clock_sec": experiment_elapsed,
        "avg_epoch_time_sec": dash.epoch_stats.avg or None,
        "avg_iteration_time_sec": dash.iter_stats.avg or None,
        "fastest_iteration_sec": dash.iter_stats.fastest, "slowest_iteration_sec": dash.iter_stats.slowest,
        "fastest_epoch_sec": dash.epoch_stats.fastest, "slowest_epoch_sec": dash.epoch_stats.slowest,
        "total_images_processed": total_images_processed,
        "avg_images_per_sec": (total_images_processed / experiment_elapsed) if experiment_elapsed > 0 else None,
        "peak_gpu_mem_mb": final_hw.get("gpu_mem_used_mb"),
        "avg_gpu_util_pct": final_hw.get("gpu_util_pct"),
        "avg_cpu_pct": final_hw.get("cpu_pct"), "avg_ram_gb": final_hw.get("ram_used_gb"),
        "total_sync_time_sec": total_sync_time,
        "checkpoint_path": None,  # caller fills this in once the checkpoint is written
        "random_seed": args.seed, "status": status,
    }

    result = {
        "log_data": log_data,
        "sync_history": sync_history,
        "global_model": global_model,
        "comm_rounds": comm_rounds,
        "timer": timer,
        "experiment_id": experiment_id,
        "distribution": distribution_label,
        "training_start": training_start_iso,
        "training_finish": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_wall_clock_sec": time.perf_counter() - experiment_start,
        "best_accuracy": best_acc,
        "best_epoch": best_epoch,
        "total_iterations": global_iter,
        "sync_count": sync_count,
        "avg_images_per_sec": (total_images_processed / (time.perf_counter() - experiment_start)) if global_iter else 0.0,
        "avg_batches_per_sec": dash.iter_stats.avg and (1.0 / dash.iter_stats.avg),
        "experiment_summary_row": experiment_summary_row,
        "dashboard": dash,
    }
    return result
