\
"""
Semaine 6 — Gestion simple des checkpoints.

Objectif E3 :
- lister les checkpoints ;
- garder seulement les N derniers si nécessaire ;
- produire un rapport.

Usage :
    python -m e3_pipeline.checkpoint_manager --run-dir outputs/training_runs/mock_week6_run --keep-last 2
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import List, Tuple


DEFAULT_RUN_DIR = Path("outputs/training_runs/mock_week6_run")


def parse_checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.replace("checkpoint-", ""))
    except ValueError:
        return -1


def list_checkpoints(run_dir: Path) -> List[Path]:
    return sorted(run_dir.glob("checkpoint-*"), key=parse_checkpoint_step)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gestion checkpoints semaine 6")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--keep-last", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {args.run_dir}")

    checkpoints = list_checkpoints(args.run_dir)
    removed: List[str] = []

    if args.keep_last is not None and args.keep_last >= 0:
        to_remove = checkpoints[:-args.keep_last] if args.keep_last > 0 else checkpoints
        for ckpt in to_remove:
            removed.append(str(ckpt))
            if not args.dry_run:
                shutil.rmtree(ckpt)

    remaining = list_checkpoints(args.run_dir)

    report = {
        "run_dir": str(args.run_dir),
        "keep_last": args.keep_last,
        "dry_run": args.dry_run,
        "removed": removed,
        "remaining": [str(p) for p in remaining],
    }

    report_path = args.run_dir / "checkpoint_manager_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Checkpoints avant : {len(checkpoints)}")
    print(f"Supprimés         : {len(removed)}")
    print(f"Restants          : {len(remaining)}")
    print(f"Rapport           : {report_path}")


if __name__ == "__main__":
    main()
