"""Hardware and Python environment audit for the Clinical Segmentation Benchmark."""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import scipy
import nibabel
import pandas as pd
import matplotlib
import sklearn
import torch


def get_cpu_name() -> str:
    """Return a descriptive CPU model string on Windows or POSIX."""
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(val).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def collect_env_audit() -> dict:
    """Collect hardware, OS, library versions, and determinism configuration."""
    vm = psutil.virtual_memory()
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": {
            "model": get_cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_processors": psutil.cpu_count(logical=True),
        },
        "memory": {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
        },
        "accelerator": {
            "cuda_available": cuda_available,
            "device": "cuda:0" if cuda_available else "cpu",
            "gpu_name": gpu_name,
        },
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "packages": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "nibabel": nibabel.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit-learn": sklearn.__version__,
            "psutil": psutil.__version__,
        },
        "determinism": {
            "torch_num_threads": torch.get_num_threads(),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_available": torch.backends.cudnn.is_available(),
        },
    }
    return audit


def main() -> None:
    out_path = Path("results/env_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit = collect_env_audit()
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved hardware & environment audit to {out_path}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
