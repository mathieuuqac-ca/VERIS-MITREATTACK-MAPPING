\
"""
Semaine 6 — Monitoring entraînement.

Objectif E3 :
- lire un trainer_state.json ;
- extraire la courbe de loss ;
- exporter loss_history.csv ;
- générer loss_curve.png ;
- résumer les checkpoints ;
- produire un rapport training_monitor_report.json.

Usage :
    python -m e3_pipeline.training_monitor --run-dir outputs/training_runs/mock_week6_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_RUN_DIR = Path("outputs/training_runs/mock_week6_run")


def load_trainer_state(run_dir: Path) -> Dict[str, Any]:
    candidates = [
        run_dir / "trainer_state.json",
        *sorted(run_dir.glob("checkpoint-*/trainer_state.json")),
    ]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Aucun trainer_state.json trouvé dans {run_dir}")


def extract_loss_history(state: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for item in state.get("log_history", []):
        if "loss" in item and "step" in item:
            rows.append(
                {
                    "step": item.get("step"),
                    "loss": item.get("loss"),
                    "learning_rate": item.get("learning_rate"),
                    "epoch": item.get("epoch"),
                }
            )
    return pd.DataFrame(rows)


def summarize_checkpoints(run_dir: Path) -> List[Dict[str, Any]]:
    checkpoints = []
    for ckpt in sorted(run_dir.glob("checkpoint-*")):
        step_text = ckpt.name.replace("checkpoint-", "")
        try:
            step = int(step_text)
        except ValueError:
            step = None

        state_file = ckpt / "trainer_state.json"
        best_metric = None
        if state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
                best_metric = state.get("best_metric")
            except Exception:
                pass

        checkpoints.append(
            {
                "checkpoint": ckpt.name,
                "path": str(ckpt),
                "step": step,
                "best_metric": best_metric,
            }
        )
    return checkpoints


def plot_loss(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(df["step"], df["loss"], marker="o")
    plt.xlabel("Step")
    plt.ylabel("Training loss")
    plt.title("Courbe de loss — entraînement")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitoring entraînement semaine 6")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise FileNotFoundError(
            f"Dossier de run introuvable : {args.run_dir}\n"
            "Lancez d'abord : python -m e3_pipeline.mock_training_run"
        )

    state = load_trainer_state(args.run_dir)
    loss_df = extract_loss_history(state)
    checkpoints = summarize_checkpoints(args.run_dir)

    loss_csv = args.run_dir / "loss_history.csv"
    loss_png = args.run_dir / "loss_curve.png"
    report_json = args.run_dir / "training_monitor_report.json"
    checkpoints_csv = args.run_dir / "checkpoints_summary.csv"

    if not loss_df.empty:
        loss_df.to_csv(loss_csv, index=False)
        plot_loss(loss_df, loss_png)

    pd.DataFrame(checkpoints).to_csv(checkpoints_csv, index=False)

    report = {
        "run_dir": str(args.run_dir),
        "global_step": state.get("global_step"),
        "num_loss_points": int(len(loss_df)),
        "first_loss": float(loss_df["loss"].iloc[0]) if not loss_df.empty else None,
        "last_loss": float(loss_df["loss"].iloc[-1]) if not loss_df.empty else None,
        "min_loss": float(loss_df["loss"].min()) if not loss_df.empty else None,
        "num_checkpoints": len(checkpoints),
        "loss_csv": str(loss_csv),
        "loss_curve": str(loss_png),
        "checkpoints_csv": str(checkpoints_csv),
    }

    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("OK : monitoring généré")
    print(f"Loss CSV       : {loss_csv}")
    print(f"Loss curve     : {loss_png}")
    print(f"Checkpoints CSV: {checkpoints_csv}")
    print(f"Rapport        : {report_json}")
    print("Résumé         :", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
