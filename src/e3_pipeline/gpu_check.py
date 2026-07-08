\
"""
Semaine 6 — Vérification environnement GPU / entraînement.

Objectif E3 :
- vérifier si Python, PyTorch et CUDA sont disponibles ;
- récupérer les infos GPU si possible ;
- écrire un rapport dans outputs/training_environment_report.json.

Usage :
    python -m e3_pipeline.gpu_check
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


DEFAULT_OUTPUT = Path("outputs/training_environment_report.json")


def run_command(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return (result.stdout or result.stderr).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def collect_environment() -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "nvidia_smi_output": "",
        "torch_available": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpus": [],
    }

    if report["nvidia_smi_available"]:
        report["nvidia_smi_output"] = run_command(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader",
            ]
        )

    try:
        import torch  # type: ignore

        report["torch_available"] = True
        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_version"] = torch.version.cuda
        report["gpu_count"] = torch.cuda.device_count()

        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            report["gpus"].append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "major": props.major,
                    "minor": props.minor,
                }
            )

    except Exception as exc:
        report["torch_error"] = str(exc)

    return report


def main() -> None:
    report = collect_environment()
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== Rapport environnement entraînement ===")
    print(f"Python      : {report['python_version'].split()[0]}")
    print(f"OS          : {report['platform']}")
    print(f"PyTorch     : {report['torch_version'] or 'non installé'}")
    print(f"CUDA dispo  : {report['cuda_available']}")
    print(f"GPU count   : {report['gpu_count']}")
    if report["gpus"]:
        for gpu in report["gpus"]:
            print(f"GPU {gpu['index']}     : {gpu['name']} ({gpu['total_memory_gb']} GB)")
    print(f"Rapport écrit : {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
