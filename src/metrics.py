from dataclasses import dataclass
import os
import time
import psutil

@dataclass
class SystemMetrics:
    cpu: float
    ram: float
    gpu: float | None
    gpu_label: str
    gpu_memory_gb: float | None
    gpu_memory_pct: float | None
    gpu_name: str
    process_memory_gb: float

def get_system_metrics() -> SystemMetrics:
    """Measure only the dashboard/YOLO process, not whole-machine activity."""
    process = psutil.Process(os.getpid())
    cpu_count = max(psutil.cpu_count(logical=True) or 1, 1)
    process_cpu = min(100.0, process.cpu_percent(interval=0.1) / cpu_count)
    process_rss = process.memory_info().rss
    process_ram = (process_rss / psutil.virtual_memory().total) * 100
    gpu = None
    label = "Per-process GPU unavailable"
    gpu_memory_gb = None
    gpu_memory_pct = None
    gpu_name = "Unavailable"
    nvml_ready = False
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml_ready = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode(errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        pid = os.getpid()
        device_memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        process_memory = 0
        process_getters = []
        for preferred, legacy in (
            ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses"),
            ("nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses"),
        ):
            getter = getattr(pynvml, preferred, None) or getattr(pynvml, legacy, None)
            if getter is not None:
                process_getters.append(getter)
        for getter in process_getters:
            try:
                process_memory += sum((item.usedGpuMemory or 0) for item in getter(handle) if item.pid == pid)
            except Exception:
                pass
        if process_memory:
            gpu_memory_gb = round(process_memory / (1024 ** 3), 2)
            gpu_memory_pct = round((process_memory / device_memory.total) * 100, 1)
        if hasattr(pynvml, "nvmlDeviceGetProcessUtilization"):
            try:
                samples = pynvml.nvmlDeviceGetProcessUtilization(handle, int(time.time() * 1_000) - 2_000)
                matching = [sample.smUtil for sample in samples if sample.pid == pid]
                if matching:
                    gpu, label = round(sum(matching) / len(matching), 1), "Detection GPU"
            except Exception:
                pass
        # A visible NVIDIA device with no process GPU allocation means the
        # current detector is running on CPU. Report zero, not whole-device
        # usage or an ambiguous N/A.
        if gpu is None and process_memory == 0:
            gpu, gpu_memory_gb, gpu_memory_pct = 0.0, 0.0, 0.0
            label = "GPU available; detection on CPU"
        pynvml.nvmlShutdown()
    except Exception:
        pass
    # NVML can identify the GPU even when the current detector has no GPU
    # allocation (for example, a CPU-only PyTorch build). In that case zero
    # is the accurate detector VRAM value; never expose an ambiguous N/A.
    if nvml_ready and gpu_memory_gb is None:
        gpu_memory_gb, gpu_memory_pct = 0.0, 0.0
    if nvml_ready and gpu is None:
        gpu, label = 0.0, "GPU available; detection on CPU"
    process_memory_gb = round(process_rss / (1024 ** 3), 2)
    return SystemMetrics(round(process_cpu, 1), round(process_ram, 1), gpu, label, gpu_memory_gb, gpu_memory_pct, gpu_name, process_memory_gb)

def adaptive_rank(metrics: SystemMetrics) -> int:
    """Choose a conservative adapter rank from live resource pressure."""
    pressure = max(metrics.cpu, metrics.ram)
    if metrics.gpu is not None:
        pressure = max(pressure, metrics.gpu)
    if pressure >= 85: return 4
    if pressure >= 65: return 8
    if pressure >= 45: return 16
    return 32
