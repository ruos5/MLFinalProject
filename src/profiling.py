"""Measured (never estimated) runtime and memory.

* Stage wall-clock time with time.perf_counter.
* Peak RSS sampled with psutil in a background thread (the `resource` module does not exist
  on Windows). The sampler also records the RSS at start and stop.
"""
from __future__ import annotations

import os
import platform
import threading
import time
from contextlib import contextmanager

import psutil


class PeakRSSSampler:
    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.proc = psutil.Process(os.getpid())
        self.peak_bytes = 0
        self.n_samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        rss = self.proc.memory_info().rss
        self.n_samples += 1
        if rss > self.peak_bytes:
            self.peak_bytes = rss

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def start(self) -> "PeakRSSSampler":
        self._sample()
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=5)
        self._sample()
        # On Windows psutil also exposes the OS-tracked peak working set; use the larger value.
        peak_wset = getattr(self.proc.memory_info(), "peak_wset", 0) or 0
        self.peak_bytes = max(self.peak_bytes, peak_wset)
        return self.peak_mb

    @property
    def peak_mb(self) -> float:
        return round(self.peak_bytes / (1024 * 1024), 1)


class StageTimer:
    def __init__(self):
        self.stages: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = round(self.stages.get(name, 0.0) + time.perf_counter() - t, 4)

    def total(self) -> float:
        return round(time.perf_counter() - self._t0, 4)


def cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def machine_info() -> dict:
    return {
        "cpu_model": cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
    }
