"""
Prédictions avec le modèle FINE_TUNE entraîné sur mappings officiels.

Objectif :
- charger le modèle entraîné ;
- prédire ATT&CK pour chaque valeur VERIS rencontrée dans les incidents ;
- produire un fichier compatible evaluate_predictions.py.

Commande :
    python -m e3_pipeline.predict_finetune_solution --limit 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import joblib


DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_OUTPUT = Path("outputs/finetune_trained_predictions.jsonl")
DEFAULT_MODEL_DIR = Path("models/finetune_veris_attack")


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

            if limit is not None and len(rows) >= limit:
                break

    return rows


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(obj, ensure_ascii=False) + "\n")


def ensure_list(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    return [str(value).strip()]


def incident_to_veris_texts(incident: Dict[str, Any]) -> List[str]:
    field_to_group = {
        "veris_actor": "actor",
        "veris_action": "action",
        "veris_asset": "asset",
        "veris_attribute": "attribute",
    }

    texts = []

    for field_name, group in field_to_group.items():
        for value in ensure_list(incident.get(field_name, [])):
            texts.append(
                f"capability_group: {group}\n"
                f"veris_id: {group}.{value}\n"
                f"veris_value: {value}"
            )

    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prédiction FINE_TUNE entraîné")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    model_path = args.model_dir / "model.joblib"
    mlb_path = args.model_dir / "label_binarizer.joblib"

    if not model_path.exists() or not mlb_path.exists():
        raise FileNotFoundError(
            "Modèle FINE_TUNE introuvable. Lance d'abord : "
            "python -m e3_pipeline.train_finetune_veris_attack_model"
        )

    if args.output.exists():
        args.output.unlink()

    model = joblib.load(model_path)
    mlb = joblib.load(mlb_path)

    incidents = read_jsonl(args.input, limit=args.limit)

    for incident in incidents:
        incident_id = str(incident.get("incident_id", ""))
        veris_texts = incident_to_veris_texts(incident)

        predicted: Set[str] = set()
        confidence_values = []

        for text in veris_texts:
            probabilities = model.predict_proba([text])[0]

            scored = [
                (label, float(score))
                for label, score in zip(mlb.classes_, probabilities)
            ]

            scored.sort(key=lambda item: item[1], reverse=True)

            selected = [
                (label, score)
                for label, score in scored
                if score >= args.threshold
            ][: args.top_k]

            for label, score in selected:
                predicted.add(label)
                confidence_values.append(score)

        confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.0
        )

        append_jsonl(
            args.output,
            {
                "incident_id": incident_id,
                "predicted_attack_ids": sorted(predicted),
                "confidence": round(confidence, 4),
                "justification": (
                    "Prédiction issue du modèle FINE_TUNE entraîné localement "
                    "sur les mappings VERIS -> ATT&CK officiels."
                ),
                "matched_veris_fields": veris_texts,
            },
        )

    print("OK : prédictions FINE_TUNE entraîné générées")
    print(f"Sortie : {args.output}")
    print(f"Incidents : {len(incidents)}")


if __name__ == "__main__":
    main()