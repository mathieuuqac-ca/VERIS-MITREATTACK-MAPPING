"""
Export final des solutions au format attendu par le sujet.

Objectif :
- créer les dossiers :
    Solution/Solution_PROMPT
    Solution/Solution_RAG
    Solution/Solution_FINE_TUNE

- produire 7 fichiers JSON par approche, un par capability group VERIS ;
- convertir les prédictions par incident en mappings VERIS -> MITRE ATT&CK ;
- conserver les preuves : incidents utilisés, scores, méthode, source.

Commande :
    python -m e3_pipeline.export_solution_jsons
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_INCIDENTS = Path("data/processed/incidents_clean.jsonl")
DEFAULT_GROUND_TRUTH = Path("data/processed/ground_truth_attack_mapping.jsonl")
DEFAULT_OUTPUT_DIR = Path("Solution")


CAPABILITY_GROUPS = {
    "actor": "veris_actor",
    "action": "veris_action",
    "asset": "veris_asset",
    "attribute": "veris_attribute",
    "victim": None,
    "impact": None,
    "discovery_method": None,
}


EXPERIMENTS = {
    "PROMPT": {
        "folder": "Solution_PROMPT",
        "prediction_file": Path("outputs/predictions_zero_shot_api_20.jsonl"),
        "fallback_prediction_file": Path("outputs/predictions_zero_shot.jsonl"),
        "description": "LLM zéro-shot via API Together.",
    },
    "RAG": {
        "folder": "Solution_RAG",
        "prediction_file": Path("outputs/rag/rag_predictions_api_20.jsonl"),
        "fallback_prediction_file": Path("outputs/rag/rag_predictions_api.jsonl"),
        "description": "LLM avec récupération de contexte MITRE ATT&CK.",
    },
    "FINE_TUNE": {
        "folder": "Solution_FINE_TUNE",
        "prediction_file": Path("outputs/finetune_trained_predictions.jsonl"),
        "fallback_prediction_file": Path("outputs/hf_model_predictions.jsonl"),
        "description": "Modèle entraîné localement sur les mappings officiels VERIS -> ATT&CK.",
    },
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def normalize_to_list(value: Any) -> List[str]:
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


def normalize_attack_ids(value: Any) -> List[str]:
    ids = normalize_to_list(value)
    cleaned = []

    for attack_id in ids:
        attack_id = str(attack_id).strip().upper()
        if attack_id.startswith("T"):
            cleaned.append(attack_id)

    return sorted(set(cleaned))


def load_incidents(path: Path) -> Dict[str, Dict[str, Any]]:
    incidents = read_jsonl(path)
    return {
        str(row.get("incident_id")): row
        for row in incidents
        if row.get("incident_id")
    }


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    predictions = read_jsonl(path)
    output: Dict[str, Dict[str, Any]] = {}

    for row in predictions:
        incident_id = str(row.get("incident_id", ""))
        if not incident_id:
            continue

        output[incident_id] = {
            "incident_id": incident_id,
            "predicted_attack_ids": normalize_attack_ids(row.get("predicted_attack_ids", [])),
            "confidence": row.get("confidence", 0.0),
            "justification": row.get("justification", ""),
            "raw": row,
        }

    return output


def load_ground_truth(path: Path) -> Dict[str, List[str]]:
    rows = read_jsonl(path)
    output: Dict[str, List[str]] = {}

    for row in rows:
        incident_id = str(row.get("incident_id", ""))
        if not incident_id:
            continue

        output[incident_id] = normalize_attack_ids(row.get("expert_attack_ids", []))

    return output


def choose_prediction_file(config: Dict[str, Any]) -> Path:
    prediction_file = config["prediction_file"]
    fallback_file = config["fallback_prediction_file"]

    if prediction_file.exists():
        return prediction_file

    if fallback_file.exists():
        return fallback_file

    raise FileNotFoundError(
        f"Aucun fichier de prédiction trouvé pour {config}. "
        f"Testé : {prediction_file} et {fallback_file}"
    )


def make_veris_id(group: str, value: str) -> str:
    clean = value.replace(":", ".").replace(" ", "_")
    return f"{group}.{clean}"


def aggregate_group_mapping(
    group_name: str,
    veris_field_name: Optional[str],
    incidents: Dict[str, Dict[str, Any]],
    predictions: Dict[str, Dict[str, Any]],
    ground_truth: Dict[str, List[str]],
    method_name: str,
) -> List[Dict[str, Any]]:
    """
    Agrège les prédictions par valeur VERIS.

    Exemple :
    action.hacking.variety:Exploit vuln
    -> T1190
    """

    if veris_field_name is None:
        return []

    buckets: Dict[str, Dict[str, Any]] = {}

    for incident_id, incident in incidents.items():
        veris_values = normalize_to_list(incident.get(veris_field_name, []))

        if not veris_values:
            continue

        prediction = predictions.get(incident_id, {})
        predicted_attack_ids = normalize_attack_ids(prediction.get("predicted_attack_ids", []))
        expert_attack_ids = normalize_attack_ids(ground_truth.get(incident_id, []))

        confidence = prediction.get("confidence", 0.0)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0

        for veris_value in veris_values:
            if veris_value not in buckets:
                buckets[veris_value] = {
                    "veris_id": make_veris_id(group_name, veris_value),
                    "veris_value": veris_value,
                    "capability_group": group_name,
                    "attack_counter": defaultdict(int),
                    "expert_counter": defaultdict(int),
                    "confidence_values": [],
                    "evidence_incidents": [],
                    "method": method_name,
                }

            bucket = buckets[veris_value]

            for attack_id in predicted_attack_ids:
                bucket["attack_counter"][attack_id] += 1

            for attack_id in expert_attack_ids:
                bucket["expert_counter"][attack_id] += 1

            if predicted_attack_ids:
                bucket["confidence_values"].append(confidence)

            bucket["evidence_incidents"].append(
                {
                    "incident_id": incident_id,
                    "predicted_attack_ids": predicted_attack_ids,
                    "expert_attack_ids": expert_attack_ids,
                }
            )

    mappings: List[Dict[str, Any]] = []

    for veris_value, bucket in buckets.items():
        attack_counter = dict(bucket["attack_counter"])
        expert_counter = dict(bucket["expert_counter"])

        attack_ids = sorted(
            attack_counter.keys(),
            key=lambda attack_id: (-attack_counter[attack_id], attack_id),
        )

        expert_attack_ids_observed = sorted(
            expert_counter.keys(),
            key=lambda attack_id: (-expert_counter[attack_id], attack_id),
        )

        confidence_values = bucket["confidence_values"]
        average_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.0
        )

        mappings.append(
            {
                "veris_id": bucket["veris_id"],
                "veris_value": veris_value,
                "capability_group": group_name,
                "attack_ids": attack_ids,
                "expert_attack_ids_observed": expert_attack_ids_observed,
                "support_count": len(bucket["evidence_incidents"]),
                "average_confidence": round(average_confidence, 4),
                "method": method_name,
                "evidence_incidents": bucket["evidence_incidents"],
            }
        )

    mappings.sort(key=lambda item: (-item["support_count"], item["veris_id"]))

    return mappings


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def export_solution(
    method_name: str,
    config: Dict[str, Any],
    incidents: Dict[str, Dict[str, Any]],
    ground_truth: Dict[str, List[str]],
    output_root: Path,
) -> Dict[str, Any]:
    prediction_file = choose_prediction_file(config)
    predictions = load_predictions(prediction_file)

    solution_dir = output_root / config["folder"]
    solution_dir.mkdir(parents=True, exist_ok=True)

    manifest_files = []

    for group_name, veris_field_name in CAPABILITY_GROUPS.items():
        mappings = aggregate_group_mapping(
            group_name=group_name,
            veris_field_name=veris_field_name,
            incidents=incidents,
            predictions=predictions,
            ground_truth=ground_truth,
            method_name=method_name,
        )

        payload = {
            "format": "veris_to_mitre",
            "method": method_name,
            "description": config["description"],
            "capability_group": group_name,
            "source_prediction_file": str(prediction_file),
            "number_of_mappings": len(mappings),
            "veris_to_mitre": mappings,
        }

        output_file = solution_dir / f"{group_name}.json"
        write_json(output_file, payload)

        manifest_files.append(
            {
                "capability_group": group_name,
                "file": str(output_file),
                "number_of_mappings": len(mappings),
            }
        )

    manifest = {
        "method": method_name,
        "folder": str(solution_dir),
        "description": config["description"],
        "source_prediction_file": str(prediction_file),
        "files": manifest_files,
    }

    write_json(solution_dir / "manifest.json", manifest)

    return manifest


def main() -> None:
    incidents = load_incidents(DEFAULT_INCIDENTS)
    ground_truth = load_ground_truth(DEFAULT_GROUND_TRUTH)

    if not incidents:
        raise RuntimeError(f"Aucun incident trouvé dans {DEFAULT_INCIDENTS}")

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    global_manifest = {
        "project": "Mapping automatique VERIS vers MITRE ATT&CK",
        "format": "veris_to_mitre",
        "input_incidents": str(DEFAULT_INCIDENTS),
        "ground_truth": str(DEFAULT_GROUND_TRUTH),
        "number_of_incidents": len(incidents),
        "solutions": [],
    }

    for method_name, config in EXPERIMENTS.items():
        manifest = export_solution(
            method_name=method_name,
            config=config,
            incidents=incidents,
            ground_truth=ground_truth,
            output_root=DEFAULT_OUTPUT_DIR,
        )
        global_manifest["solutions"].append(manifest)

    write_json(DEFAULT_OUTPUT_DIR / "manifest.json", global_manifest)

    print("OK : export final généré")
    print(f"Dossier : {DEFAULT_OUTPUT_DIR}")
    print("Solutions générées :")
    for solution in global_manifest["solutions"]:
        print(f"- {solution['method']} : {solution['folder']}")


if __name__ == "__main__":
    main()