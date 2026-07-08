\
"""
Semaine 5 — Journalisation des expériences.

Écrit toujours en local dans outputs/experiments/<run_id>/.
Si --mlflow est utilisé et que MLflow est disponible, log aussi dans MLflow.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class ExperimentTracker:
    def __init__(
        self,
        experiment_name: str,
        base_dir: Path = Path("outputs/experiments"),
        use_mlflow: bool = False,
    ) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name
        self.run_id = f"{experiment_name}_{timestamp}"
        self.run_dir = base_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.params: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.mlflow = None
        self._mlflow_run = None

        if use_mlflow:
            try:
                import mlflow  # type: ignore
                self.mlflow = mlflow
                self.mlflow.set_experiment(experiment_name)
                self._mlflow_run = self.mlflow.start_run(run_name=self.run_id)
            except Exception as exc:
                logging.warning("MLflow indisponible, journalisation locale uniquement : %s", exc)
                self.mlflow = None
                self._mlflow_run = None

    def log_params(self, params: Dict[str, Any]) -> None:
        self.params.update(params)
        (self.run_dir / "params.json").write_text(
            json.dumps(self.params, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self.mlflow:
            self.mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: Dict[str, Any]) -> None:
        self.metrics.update(metrics)
        (self.run_dir / "metrics.json").write_text(
            json.dumps(self.metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self.mlflow:
            numeric_metrics = {
                key: float(value)
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            }
            if numeric_metrics:
                self.mlflow.log_metrics(numeric_metrics)

    def log_artifact(self, path: Path, name: Optional[str] = None) -> None:
        if not path.exists():
            return

        target = self.run_dir / (name or path.name)

        if path.is_file():
            shutil.copy2(path, target)
        elif path.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(path, target)

        if self.mlflow:
            self.mlflow.log_artifact(str(path))

    def finish(self) -> None:
        summary = {
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "params": self.params,
            "metrics": self.metrics,
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if self.mlflow and self._mlflow_run:
            self.mlflow.end_run()
