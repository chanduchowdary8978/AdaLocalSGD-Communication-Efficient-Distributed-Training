"""
common/hardware.py

Best-effort hardware telemetry (CPU/RAM via psutil, GPU via pynvml/NVML).
Degrades gracefully: if a dependency is missing, or NVML init fails (no
NVIDIA GPU, driver issue, etc.), every reading simply comes back as None
instead of raising. Logging must never crash training or slow it down
meaningfully, so all snapshot functions are cheap and safe to call from a
hot loop (see DASHBOARD_POLL_INTERVAL_SEC for how the dashboard throttles
actual polling frequency).
"""

import platform
import socket

try:
    import psutil
    _PSUTIL_OK = True
except ImportError:
    _PSUTIL_OK = False

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False

# How often the dashboard/logger should actually query hardware sensors.
# Cached between polls so per-iteration overhead stays negligible.
DASHBOARD_POLL_INTERVAL_SEC = 1.0


def cpu_snapshot():
    if not _PSUTIL_OK:
        return {"cpu_pct": None, "ram_used_gb": None, "ram_total_gb": None,
                "disk_read_mbps": None, "disk_write_mbps": None}
    try:
        vm = psutil.virtual_memory()
        return {
            "cpu_pct": psutil.cpu_percent(interval=None),
            "ram_used_gb": vm.used / (1024 ** 3),
            "ram_total_gb": vm.total / (1024 ** 3),
        }
    except Exception:
        return {"cpu_pct": None, "ram_used_gb": None, "ram_total_gb": None}


def gpu_snapshot(device_index=0):
    if not _NVML_OK:
        return {
            "gpu_name": None, "gpu_util_pct": None,
            "gpu_mem_used_mb": None, "gpu_mem_total_mb": None,
            "gpu_temp_c": None, "gpu_power_w": None, "gpu_clock_mhz": None,
        }
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        try:
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        except Exception:
            temp = None
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:
            power = None
        try:
            clock = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
        except Exception:
            clock = None
        return {
            "gpu_name": name,
            "gpu_util_pct": util.gpu,
            "gpu_mem_used_mb": mem.used / (1024 ** 2),
            "gpu_mem_total_mb": mem.total / (1024 ** 2),
            "gpu_temp_c": temp,
            "gpu_power_w": power,
            "gpu_clock_mhz": clock,
        }
    except Exception:
        return {
            "gpu_name": None, "gpu_util_pct": None,
            "gpu_mem_used_mb": None, "gpu_mem_total_mb": None,
            "gpu_temp_c": None, "gpu_power_w": None, "gpu_clock_mhz": None,
        }


def static_system_info():
    """One-off, slow-changing info for metadata.csv — safe to call once per run."""
    import torch
    info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_version": str(torch.backends.cudnn.version()) if torch.cuda.is_available() and torch.backends.cudnn.is_available() else None,
        "cpu_name": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "hostname": socket.gethostname(),
    }
    if torch.cuda.is_available():
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            info["gpu_name"] = None
    else:
        info["gpu_name"] = None

    if _PSUTIL_OK:
        try:
            info["ram_total_gb"] = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            info["ram_total_gb"] = None
    else:
        info["ram_total_gb"] = None

    return info
