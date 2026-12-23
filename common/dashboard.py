"""
common/dashboard.py

Professional-runner-style live progress display (PyTorch Lightning /
DeepSpeed / Megatron-LM style), covering four nested levels every
iteration: batch -> epoch -> experiment -> entire reviewer-1 pipeline.

Environment-aware:
    - Interactive TTY: full block redrawn in place every iteration using
      ANSI cursor movement (no scrollback spam, no flicker — the block is
      cleared line-by-line before being rewritten).
    - Non-interactive (redirected to a file / piped / no TTY): no cursor
      control (which would otherwise corrupt the log with escape codes) —
      instead prints a compact single-line summary, throttled to avoid
      flooding the log across millions of iterations.

Either way, ALL metrics are also written to the CSV logs every iteration
via common/csv_logger — the dashboard is a *view*, not the source of truth.

Hardware polling (psutil/pynvml) is throttled independently of the render
rate (see common.hardware.DASHBOARD_POLL_INTERVAL_SEC) so per-iteration
overhead stays negligible even though the dashboard itself "updates" every
iteration.
"""

import shutil
import sys
import time
from collections import deque

from common.hardware import cpu_snapshot, gpu_snapshot, DASHBOARD_POLL_INTERVAL_SEC

RESET = "\033[0m"
COLORS = {"green": "\033[92m", "yellow": "\033[93m", "blue": "\033[94m", "red": "\033[91m", "bold": "\033[1m"}


def _c(text, color):
    if not sys.stdout.isatty():
        return text
    return f"{COLORS.get(color, '')}{text}{RESET}"


def _fmt_duration(seconds):
    if seconds is None or seconds != seconds:  # None or NaN
        return "0s"
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _fmt_pct(x):
    return f"{x:.2f}%" if x == x and x is not None else "0.00%"


def _fmt_num(x, fmt="{:.1f}"):
    return fmt.format(x) if x is not None and x == x else "0"


def _fmt_clock(ts):
    return time.strftime("%I:%M:%S %p", time.localtime(ts)) if ts else "n/a"


class RollingStats:
    """Tracks running average / fastest / slowest for a stream of durations."""

    def __init__(self, maxlen=200):
        self._recent = deque(maxlen=maxlen)
        self.count = 0
        self.total = 0.0
        self.fastest = None
        self.slowest = None

    def add(self, value):
        self.count += 1
        self.total += value
        self._recent.append(value)
        self.fastest = value if self.fastest is None else min(self.fastest, value)
        self.slowest = value if self.slowest is None else max(self.slowest, value)

    @property
    def avg(self):
        return (self.total / self.count) if self.count else 0.0

    @property
    def recent_avg(self):
        return (sum(self._recent) / len(self._recent)) if self._recent else 0.0


class Dashboard:
    """One Dashboard instance per training run (main.py / noniidmain.py process)."""

    def __init__(self, pipeline_ctx=None, min_render_interval_sec=0.05, throttled_plain_interval_sec=2.0):
        self.is_tty = sys.stdout.isatty()
        self.pipeline_ctx = pipeline_ctx or {}
        self._last_render = 0.0
        self._min_render_interval = min_render_interval_sec
        self._last_plain_print = 0.0
        self._plain_interval = throttled_plain_interval_sec
        self._prev_lines = 0
        self._hw_cache = {}
        self._hw_cache_time = 0.0

        self.iter_stats = RollingStats()
        self.epoch_stats = RollingStats()

    def _hw(self):
        now = time.perf_counter()
        if now - self._hw_cache_time >= DASHBOARD_POLL_INTERVAL_SEC or not self._hw_cache:
            hw = cpu_snapshot()
            hw.update(gpu_snapshot())
            self._hw_cache = hw
            self._hw_cache_time = now
        return self._hw_cache

    def _term_width(self):
        try:
            return shutil.get_terminal_size().columns
        except Exception:
            return 100

    def _clip(self, line):
        w = self._term_width()
        return line if len(line) <= w else line[: max(0, w - 1)]

    # ------------------------------------------------------------------
    def render_iteration(self, *, run_ctx, epoch, epochs_total, batch, batches_total,
                          global_iter, global_iter_total, train_loss, lr, phase_times,
                          comm_ctx):
        now = time.perf_counter()
        throttle = self._min_render_interval if self.is_tty else self._plain_interval
        last = self._last_render if self.is_tty else self._last_plain_print
        is_final_batch = (batch == batches_total)
        if (now - last) < throttle and not is_final_batch:
            return
        if self.is_tty:
            self._last_render = now
        else:
            self._last_plain_print = now

        hw = self._hw()
        it_pct = 100.0 * batch / batches_total if batches_total else 0.0
        ep_pct = 100.0 * epoch / epochs_total if epochs_total else 0.0
        cur_iter_time = phase_times.get("iteration_time_sec", 0.0)
        images_per_sec = (128 * run_ctx.get("workers", 1)) / cur_iter_time if cur_iter_time > 0 else 0.0
        batches_per_sec = 1.0 / cur_iter_time if cur_iter_time > 0 else 0.0

        pctx = self.pipeline_ctx
        exp_idx = pctx.get("experiment_index", 1)
        exp_total = pctx.get("experiment_total", 1)
        overall_pct = 100.0 * (exp_idx - 1 + ep_pct / 100.0 / max(epochs_total, 1)) / max(exp_total, 1)

        if self.is_tty:
            block = self._render_full_block(
                run_ctx, epoch, epochs_total, batch, batches_total, it_pct, ep_pct,
                cur_iter_time, images_per_sec, batches_per_sec, hw, comm_ctx,
                train_loss, lr, global_iter, global_iter_total, exp_idx, exp_total, overall_pct,
            )
            self._draw_tty(block)
        else:
            line = (
                f"[{run_ctx.get('experiment_id')}] exp {exp_idx}/{exp_total} "
                f"epoch {epoch}/{epochs_total} ({ep_pct:.1f}%) batch {batch}/{batches_total} "
                f"({it_pct:.1f}%) loss={train_loss:.4f} lr={lr:.5f} "
                f"it/s={batches_per_sec:.1f} img/s={images_per_sec:.0f} "
                f"gpu={_fmt_num(hw.get('gpu_util_pct'))}% comm_round={comm_ctx.get('comm_round', 0)} K={comm_ctx.get('K', '-')}"
            )
            print(self._clip(line))

    def _render_full_block(self, run_ctx, epoch, epochs_total, batch, batches_total, it_pct, ep_pct,
                            cur_iter_time, images_per_sec, batches_per_sec, hw, comm_ctx,
                            train_loss, lr, global_iter, global_iter_total, exp_idx, exp_total, overall_pct):
        pctx = self.pipeline_ctx
        lines = []
        lines.append(_c(f"── Iteration ── batch {batch}/{batches_total}  ({it_pct:.2f}%)", "bold"))
        lines.append(
            f"  iter: {cur_iter_time*1000:.0f}ms  avg: {self.iter_stats.recent_avg*1000:.0f}ms  "
            f"fastest: {_fmt_num((self.iter_stats.fastest or 0)*1000, '{:.0f}')}ms  "
            f"slowest: {_fmt_num((self.iter_stats.slowest or 0)*1000, '{:.0f}')}ms  "
            f"img/s: {images_per_sec:.0f}  batch/s: {batches_per_sec:.1f}"
        )
        lines.append(
            f"  data: {run_ctx.get('data_time_ms', 0):.0f}ms  fwd: {run_ctx.get('fwd_time_ms', 0):.0f}ms  "
            f"bwd: {run_ctx.get('bwd_time_ms', 0):.0f}ms  optim: {run_ctx.get('optim_time_ms', 0):.0f}ms  "
            f"sync: {run_ctx.get('sync_time_ms', 0):.0f}ms"
        )
        gpu_mem = hw.get("gpu_mem_used_mb")
        gpu_mem_total = hw.get("gpu_mem_total_mb")
        gpu_mem_str = f"{gpu_mem/1024:.1f}/{gpu_mem_total/1024:.1f} GB" if gpu_mem and gpu_mem_total else "n/a (no GPU)"
        ram_str = f"{hw.get('ram_used_gb', 0):.1f}/{hw.get('ram_total_gb', 0):.1f} GB" if hw.get("ram_total_gb") else "n/a"
        lines.append(
            f"  GPU util: {_fmt_num(hw.get('gpu_util_pct'))}%  GPU mem: {gpu_mem_str}  "
            f"CPU: {_fmt_num(hw.get('cpu_pct'))}%  RAM: {ram_str}"
        )

        lines.append(_c(f"── Epoch ── {epoch}/{epochs_total}  ({ep_pct:.2f}%)", "bold"))
        elapsed_epoch = run_ctx.get("epoch_elapsed_sec", 0.0)
        remaining_epoch = (self.iter_stats.recent_avg * (batches_total - batch)) if self.iter_stats.count else 0.0
        eta_epoch = time.time() + remaining_epoch
        lines.append(
            f"  batches: {batch}/{batches_total}  elapsed: {_fmt_duration(elapsed_epoch)}  "
            f"remaining: {_fmt_duration(remaining_epoch)}  ETA: {_fmt_clock(eta_epoch)}"
        )
        lines.append(
            f"  current: {run_ctx.get('last_epoch_time_sec', 0):.2f}s  avg: {self.epoch_stats.avg:.2f}s  "
            f"fastest: {_fmt_num(self.epoch_stats.fastest, '{:.2f}')}s  slowest: {_fmt_num(self.epoch_stats.slowest, '{:.2f}')}s"
        )

        lines.append(_c(f"── Experiment ── {exp_idx}/{exp_total}", "bold"))
        exp_elapsed = run_ctx.get("experiment_elapsed_sec", 0.0)
        exp_remaining = self.epoch_stats.avg * (epochs_total - epoch) + remaining_epoch
        lines.append(
            f"  overall: {overall_pct:.2f}%  epochs finished: {epoch-1}/{epochs_total}  "
            f"iterations: {global_iter}/{global_iter_total}"
        )
        lines.append(
            f"  elapsed: {_fmt_duration(exp_elapsed)}  remaining: {_fmt_duration(exp_remaining)}  "
            f"total est: {_fmt_duration(exp_elapsed + exp_remaining)}  finish: {_fmt_clock(time.time() + exp_remaining)}"
        )

        if pctx:
            lines.append(_c("── Reviewer-1 Pipeline ──", "bold"))
            lines.append(
                f"  datasets: {pctx.get('datasets_done',0)}/{pctx.get('datasets_total',0)}  "
                f"models: {pctx.get('models_done',0)}/{pctx.get('models_total',0)}  "
                f"methods: {pctx.get('methods_done',0)}/{pctx.get('methods_total',0)}  "
                f"seeds: {pctx.get('seeds_done',0)}/{pctx.get('seeds_total',0)}"
            )
            pipe_elapsed = pctx.get("pipeline_elapsed_sec", 0.0)
            avg_exp = pctx.get("avg_experiment_sec", 0.0)
            pipe_remaining = avg_exp * (exp_total - exp_idx) + exp_remaining if avg_exp else exp_remaining
            pipe_pct = 100.0 * ((exp_idx - 1) + overall_pct * exp_total / 100.0 - (exp_idx - 1)) / max(exp_total, 1)
            pipe_pct = 100.0 * (exp_idx - 1 + ep_pct / 100.0) / max(exp_total, 1)
            lines.append(
                f"  completed experiments: {exp_idx-1}/{exp_total}  overall progress: {pipe_pct:.2f}%  "
                f"wall clock: {_fmt_duration(pipe_elapsed)}"
            )
            lines.append(
                f"  avg experiment: {_fmt_duration(avg_exp)}  pipeline ETA: {_fmt_duration(pipe_remaining)}  "
                f"expected finish: {_fmt_clock(time.time() + pipe_remaining)}"
            )

        lines.append(_c("── Training ──", "bold"))
        lines.append(
            f"  loss: {train_loss:.4f}  lr: {lr:.5f}  method: {comm_ctx.get('method','-')}  "
            f"K: {comm_ctx.get('K','-')}  comm round: {comm_ctx.get('comm_round',0)}  "
            f"comm saved: {comm_ctx.get('comm_saved_pct',0):.1f}%"
        )
        lines.append(
            f"  dataset: {run_ctx.get('dataset')}  model: {run_ctx.get('model')}  "
            f"dist: {run_ctx.get('distribution')}  seed: {run_ctx.get('seed')}  "
            f"workers: {run_ctx.get('workers')}"
        )
        return [self._clip(l) for l in lines]

    def _draw_tty(self, lines):
        out = sys.stdout
        if self._prev_lines:
            out.write(f"\033[{self._prev_lines}A")
        for line in lines:
            out.write("\033[K" + line + "\n")
        if self._prev_lines > len(lines):
            for _ in range(self._prev_lines - len(lines)):
                out.write("\033[K\n")
            out.write(f"\033[{self._prev_lines - len(lines)}A")
        self._prev_lines = len(lines)
        out.flush()

    def finalize(self):
        if self.is_tty and self._prev_lines:
            sys.stdout.write("\n")
            sys.stdout.flush()
