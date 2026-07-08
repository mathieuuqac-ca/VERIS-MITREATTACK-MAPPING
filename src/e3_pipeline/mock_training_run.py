\
"""
Semaine 6 — Simulation d'un run d'entraînement.

Pourquoi :
- E3 doit préparer l'environnement, les checkpoints et le monitoring.
- On peut valider cette infrastructure sans lancer un vrai fine-tuning GPU.

Ce script simule :
- une courbe de loss ;
- des checkpoints ;
- un fichier trainer_state.json compatible avec l'analyse ;
- un log de mémoire GPU simulé.

Usage :
    python -m e3_pipeline.mock_training_run --steps 60 --checkpoint-every 20
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List


DEFAULT_RUN_DIR = Path("outputs/training_runs/mock_week6_run")


def make_loss(step: int, total_steps: int) -> float:
    base = 1.8 * math.exp(-step / max(total_steps, 1) * 2.2) + 0.2
    noise = random.uniform(-0.04, 0.04)
    return round(max(base + noise, 0.05), 4)


def write_checkpoint(run_dir: Path, step: int, log_history: List[Dict]) -> None:
    ckpt_dir = run_dir / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "global_step": step,
        "log_history": log_history,
        "best_metric": min(item["loss"] for item in log_history if "loss" in item),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Fichier placeholder pour montrer que le checkpoint existe.
    (ckpt_dir / "README_checkpoint.txt").write_text(
        f"Checkpoint simulé à l'étape {step}. Remplacer par les vrais poids du modèle lors du fine-tuning.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation entraînement semaine 6")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)

    log_history: List[Dict] = []
    gpu_rows = []

    for step in range(1, args.steps + 1):
        loss = make_loss(step, args.steps)
        log_history.append(
            {
                "step": step,
                "loss": loss,
                "learning_rate": round(2e-5 * (1 - step / args.steps), 8),
                "epoch": round(step / args.steps * 3, 3),
            }
        )

        gpu_rows.append(
            {
                "step": step,
                "gpu_memory_used_mb": 1500 + step * 7 + random.randint(-20, 20),
                "gpu_utilization_percent": min(100, 20 + step + random.randint(-5, 5)),
            }
        )

        if step % args.checkpoint_every == 0 or step == args.steps:
            write_checkpoint(args.run_dir, step, log_history)

    (args.run_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": args.steps,
                "log_history": log_history,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (args.run_dir / "gpu_memory_log.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in gpu_rows) + "\n",
        encoding="utf-8",
    )

    print(f"OK : run simulé généré dans {args.run_dir}")
    print(f"Checkpoints : {len(list(args.run_dir.glob('checkpoint-*')))}")
    print(f"État trainer : {args.run_dir / 'trainer_state.json'}")
    print(f"GPU log      : {args.run_dir / 'gpu_memory_log.jsonl'}")


if __name__ == "__main__":
    main()
