"""
Modèle Hugging Face déjà fine-tuned — prédictions ATT&CK.

Objectif :
- lire les incidents VCDB normalisés ;
- utiliser soit un mode mock, soit un modèle Hugging Face ;
- produire un fichier de prédictions compatible avec evaluate_predictions.py.

Mode mock :
    python -m e3_pipeline.hf_model_prediction_template --mock --limit 20

Mode Hugging Face réel :
    python -m e3_pipeline.hf_model_prediction_template --limit 20

Évaluation :
    python -m e3_pipeline.evaluate_predictions --predictions outputs/hf_model_predictions.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name hf_finetuned_model_20
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_OUTPUT = Path("outputs/hf_model_predictions.jsonl")

# Modèle Hugging Face candidat.
# Tu peux le changer avec --model-id si besoin.
DEFAULT_MODEL_ID = "Sana9/securebert-vuln2attack-flat"


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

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
        text = value.strip()

        if not text:
            return []

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

        return [text]

    return [str(value).strip()]


def normalize_attack_ids(values: Any) -> List[str]:
    """
    Garde uniquement les IDs MITRE ATT&CK au format Txxxx ou Txxxx.xxx.
    Exemple : T1190, T1078, T1566.001
    """

    values = ensure_list(values)
    attack_ids: List[str] = []

    for value in values:
        text = str(value).upper().strip()

        if re.fullmatch(r"T\d{4}(?:\.\d{3})?", text):
            attack_ids.append(text)
            continue

        matches = re.findall(r"T\d{4}(?:\.\d{3})?", text)
        attack_ids.extend(matches)

    return sorted(set(attack_ids))


def incident_to_text(incident: Dict[str, Any]) -> str:
    """
    Transforme un incident VCDB/VERIS en texte d'entrée pour le modèle Hugging Face.
    """

    fields = {
        "incident_text": incident.get("incident_text", ""),
        "veris_actor": incident.get("veris_actor", []),
        "veris_action": incident.get("veris_action", []),
        "veris_asset": incident.get("veris_asset", []),
        "veris_attribute": incident.get("veris_attribute", []),
    }

    parts: List[str] = []

    for key, value in fields.items():
        if isinstance(value, list):
            value_text = ", ".join(str(item) for item in value)
        else:
            value_text = str(value)

        if value_text.strip():
            parts.append(f"{key}: {value_text}")

    return "\n".join(parts)


def mock_hf_response(incident: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mode mock : simule un modèle Hugging Face pour valider le pipeline.
    """

    incident_id = str(incident.get("incident_id", ""))
    text = incident_to_text(incident).lower()

    predicted_attack_ids: List[str] = []
    confidence = 0.10
    justification = "Mock Hugging Face : aucune technique ATT&CK évidente détectée."

    if "exploit vuln" in text or "web application" in text or "web app" in text:
        predicted_attack_ids = ["T1190"]
        confidence = 0.65
        justification = "Mock Hugging Face : exploitation de vulnérabilité ou application web détectée."

    elif "brute force" in text or "default password" in text or "password" in text:
        predicted_attack_ids = ["T1110", "T1078"]
        confidence = 0.65
        justification = "Mock Hugging Face : brute force, mot de passe faible ou identifiants détectés."

    elif "phishing" in text or "pretexting" in text or "social" in text:
        predicted_attack_ids = ["T1566"]
        confidence = 0.55
        justification = "Mock Hugging Face : social engineering ou phishing détecté."

    return {
        "incident_id": incident_id,
        "predicted_attack_ids": predicted_attack_ids,
        "confidence": confidence,
        "justification": justification,
        "matched_veris_fields": [],
    }


def predict_with_huggingface(
    incidents: List[Dict[str, Any]],
    model_id: str,
    threshold: float,
    top_k: int,
) -> List[Dict[str, Any]]:
    """
    Utilise un modèle Hugging Face de classification texte.

    Fonctionnement :
    - charge AutoTokenizer et AutoModelForSequenceClassification ;
    - transforme l'incident en texte ;
    - récupère les scores du modèle ;
    - garde les labels au-dessus du seuil ;
    - extrait uniquement les IDs ATT&CK valides.
    """

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Dépendances manquantes. Installe-les avec : "
            "python -m pip install torch transformers"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    id2label = model.config.id2label

    predictions: List[Dict[str, Any]] = []

    for incident in incidents:
        incident_id = str(incident.get("incident_id", ""))
        text = incident_to_text(incident)

        inputs = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0]

            # Cas multi-label : sigmoid.
            scores = torch.sigmoid(logits).detach().cpu().tolist()

        label_scores = []

        for idx, score in enumerate(scores):
            label = str(id2label.get(idx, f"LABEL_{idx}"))
            label_scores.append(
                {
                    "label": label,
                    "score": float(score),
                }
            )

        label_scores = sorted(
            label_scores,
            key=lambda item: item["score"],
            reverse=True,
        )

        selected_labels = [
            item for item in label_scores
            if item["score"] >= threshold
        ][:top_k]

        predicted_attack_ids = normalize_attack_ids(
            [item["label"] for item in selected_labels]
        )

        max_confidence = float(label_scores[0]["score"]) if label_scores else 0.0

        predictions.append(
            {
                "incident_id": incident_id,
                "predicted_attack_ids": predicted_attack_ids,
                "confidence": round(max_confidence, 4),
                "justification": (
                    f"Prédiction Hugging Face avec le modèle {model_id}. "
                    f"Labels sélectionnés : {selected_labels[:5]}"
                ),
                "matched_veris_fields": [],
            }
        )

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prédictions avec modèle Hugging Face fine-tuned"
    )

    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier d'entrée introuvable : {args.input}\n"
            "Lance d'abord : python -m e3_pipeline.ingest_vcdb --limit 20"
        )

    if args.output.exists():
        args.output.unlink()

    incidents = read_jsonl(args.input, limit=args.limit)

    if args.mock:
        predictions = [mock_hf_response(incident) for incident in incidents]
    else:
        predictions = predict_with_huggingface(
            incidents=incidents,
            model_id=args.model_id,
            threshold=args.threshold,
            top_k=args.top_k,
        )

    for prediction in predictions:
        append_jsonl(args.output, prediction)

    print(f"OK : {len(predictions)} prédictions Hugging Face générées")
    print(f"Sortie : {args.output}")
    print(f"Mode mock : {args.mock}")
    print(f"Modèle : {args.model_id}")


if __name__ == "__main__":
    main()