

from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REFERENCE_NAME = "veris-1.4.1_attack-19.1-enterprise"
VERIS_VERSION = "1.4.1"
ATTACK_VERSION = "19.1"

OFFICIAL_MAPPING = Path("data/processed/official_veris_attack_mapping.jsonl")
ATTACK_TECHNIQUES = Path("data/processed/attack/attack_techniques.jsonl")
INCIDENTS = Path("data/processed/incidents_clean.jsonl")

PROMPT_PREDICTIONS = Path("outputs/predictions_zero_shot_api_20.jsonl")
PROMPT_FALLBACK = Path("outputs/predictions_zero_shot.jsonl")

RAG_PREDICTIONS = Path("outputs/rag/rag_predictions_api_20.jsonl")
RAG_FALLBACK = Path("outputs/rag/rag_predictions_api.jsonl")

FINETUNE_PREDICTIONS = Path("outputs/finetune_trained_predictions.jsonl")
FINETUNE_FALLBACK = Path("outputs/hf_model_predictions.jsonl")

FINETUNE_MODEL_DIR = Path("models/finetune_veris_attack")

OUTPUT_ROOT = Path("Resultat")
SOLUTION_ROOT = Path("Solution")


SCOPES = [
    "action.hacking",
    "action.malware",
    "attribute.integrity",
    "attribute.confidentiality",
    "attribute.availability",
    "action.social",
    "value_chain.development",
]


METHODS = {
    "PROMPT": {
        "solution_dir": "Solution_PROMPT",
        "result_dir": "Resultat_PROMPT",
        "main_predictions": PROMPT_PREDICTIONS,
        "fallback_predictions": PROMPT_FALLBACK,
        "description": "LLM piloté uniquement par prompt zero-shot via API Together.",
    },
    "RAG": {
        "solution_dir": "Solution_RAG",
        "result_dir": "Resultat_RAG",
        "main_predictions": RAG_PREDICTIONS,
        "fallback_predictions": RAG_FALLBACK,
        "description": "LLM + récupération de contexte MITRE ATT&CK avant génération.",
    },
    "FINE_TUNE": {
        "solution_dir": "Solution_FINE_TUNE",
        "result_dir": "Resultat_FINE_TUNE",
        "main_predictions": FINETUNE_PREDICTIONS,
        "fallback_predictions": FINETUNE_FALLBACK,
        "description": "Modèle local entraîné sur les mappings VERIS -> ATT&CK officiels.",
    },
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def normalize_text(value: Any) -> str:
    text = str(value or "").lower().strip()
    text = text.replace(":", ".")
    text = text.replace("/", ".")
    text = text.replace("-", "_")
    text = text.replace(" ", "_")
    text = re.sub(r"[^a-z0-9_.]", "", text)
    text = re.sub(r"\.+", ".", text)
    return text.strip(".")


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


def normalize_attack_ids(value: Any) -> List[str]:
    values = ensure_list(value)
    attack_ids: List[str] = []

    for item in values:
        text = str(item).upper()
        matches = re.findall(r"T\d{4}(?:\.\d{3})?", text)
        attack_ids.extend(matches)

    return sorted(set(attack_ids))


def split_attack_id(attack_id: str) -> Tuple[str, Optional[str]]:
    """
    Pour T1059.001 :
    - technique_id = T1059
    - sub_technique_id = T1059.001
    """
    attack_id = attack_id.upper().strip()

    if "." in attack_id:
        parent = attack_id.split(".", 1)[0]
        return parent, attack_id

    return attack_id, None


def infer_scope(veris_id: str, capability_group: str = "") -> Optional[str]:
    raw = normalize_text(veris_id)
    group = normalize_text(capability_group)

    candidates = [raw, group]

    for candidate in candidates:
        if candidate.startswith("action.hacking") or candidate.startswith("hacking."):
            return "action.hacking"
        if candidate.startswith("action.malware") or candidate.startswith("malware."):
            return "action.malware"
        if candidate.startswith("action.social") or candidate.startswith("social."):
            return "action.social"
        if candidate.startswith("attribute.integrity") or candidate.startswith("integrity."):
            return "attribute.integrity"
        if candidate.startswith("attribute.confidentiality") or candidate.startswith("confidentiality."):
            return "attribute.confidentiality"
        if candidate.startswith("attribute.availability") or candidate.startswith("availability."):
            return "attribute.availability"
        if candidate.startswith("value_chain.development") or candidate.startswith("development."):
            return "value_chain.development"

    return None


def load_attack_metadata() -> Dict[str, Dict[str, Any]]:
    rows = read_jsonl(ATTACK_TECHNIQUES)
    metadata: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        attack_id = str(row.get("attack_id", "")).upper().strip()
        if not attack_id:
            continue

        metadata[attack_id] = {
            "name": row.get("attack_name") or row.get("name") or "",
            "tactics": row.get("tactics") or row.get("kill_chain_phases") or [],
            "description": row.get("description", ""),
        }

    return metadata


def load_official_capabilities() -> Dict[str, List[Dict[str, Any]]]:
    rows = read_jsonl(OFFICIAL_MAPPING)

    if not rows:
        raise FileNotFoundError(
            f"Mapping officiel introuvable : {OFFICIAL_MAPPING}\n"
            "Lance d'abord : python -m e3_pipeline.build_official_veris_attack_dataset"
        )

    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {
        scope: {} for scope in SCOPES
    }

    for row in rows:
        veris_id = str(row.get("veris_id") or row.get("veris_value") or "").strip()
        veris_value = str(row.get("veris_value") or veris_id).strip()
        capability_group = str(row.get("capability_group") or "")

        scope = infer_scope(veris_id, capability_group)

        if not scope:
            continue

        key = normalize_text(veris_id)

        if key not in grouped[scope]:
            grouped[scope][key] = {
                "veris_id": veris_id,
                "veris_value": veris_value,
                "scope": scope,
                "expert_attack_ids": set(),
                "source_files": set(),
            }

        for attack_id in normalize_attack_ids(row.get("attack_ids", [])):
            grouped[scope][key]["expert_attack_ids"].add(attack_id)

        for source_file in ensure_list(row.get("source_files", [])):
            grouped[scope][key]["source_files"].add(source_file)

    result: Dict[str, List[Dict[str, Any]]] = {}

    for scope, items in grouped.items():
        result[scope] = []

        for item in items.values():
            result[scope].append(
                {
                    "veris_id": item["veris_id"],
                    "veris_value": item["veris_value"],
                    "scope": scope,
                    "expert_attack_ids": sorted(item["expert_attack_ids"]),
                    "source_files": sorted(item["source_files"]),
                }
            )

        result[scope].sort(key=lambda row: row["veris_id"])

    return result


def choose_prediction_file(main_path: Path, fallback_path: Path) -> Optional[Path]:
    if main_path.exists():
        return main_path

    if fallback_path.exists():
        return fallback_path

    return None


def incident_value_to_scope_and_key(field_name: str, value: str) -> Tuple[Optional[str], str]:
    value_norm = normalize_text(value)

    if field_name == "veris_action":
        if value_norm.startswith("hacking."):
            return "action.hacking", normalize_text(f"action.{value}")
        if value_norm.startswith("malware."):
            return "action.malware", normalize_text(f"action.{value}")
        if value_norm.startswith("social."):
            return "action.social", normalize_text(f"action.{value}")

    if field_name == "veris_attribute":
        if value_norm.startswith("integrity."):
            return "attribute.integrity", normalize_text(f"attribute.{value}")
        if value_norm.startswith("confidentiality."):
            return "attribute.confidentiality", normalize_text(f"attribute.{value}")
        if value_norm.startswith("availability."):
            return "attribute.availability", normalize_text(f"attribute.{value}")

    return None, ""


def build_incident_prediction_index(prediction_file: Optional[Path]) -> Dict[str, Counter]:
    """
    Agrège les prédictions IA par capacité VERIS.

    Exemple :
    action.hacking.variety.Exploit_vuln -> T1190
    """

    if not prediction_file or not prediction_file.exists():
        return {}

    incidents = {
        str(row.get("incident_id")): row
        for row in read_jsonl(INCIDENTS)
        if row.get("incident_id")
    }

    predictions = read_jsonl(prediction_file)

    index: Dict[str, Counter] = defaultdict(Counter)

    for pred in predictions:
        incident_id = str(pred.get("incident_id", ""))
        attack_ids = normalize_attack_ids(pred.get("predicted_attack_ids", []))

        if not attack_ids:
            continue

        incident = incidents.get(incident_id)

        if not incident:
            continue

        for field_name in ["veris_action", "veris_attribute"]:
            for value in ensure_list(incident.get(field_name, [])):
                scope, key = incident_value_to_scope_and_key(field_name, value)

                if not scope or not key:
                    continue

                global_key = f"{scope}::{key}"

                for attack_id in attack_ids:
                    index[global_key][attack_id] += 1

    return index


def load_finetune_model():
    """
    Charge le modèle fine-tune local si disponible.
    """
    model_path = FINETUNE_MODEL_DIR / "model.joblib"
    mlb_path = FINETUNE_MODEL_DIR / "label_binarizer.joblib"

    if not model_path.exists() or not mlb_path.exists():
        return None, None

    try:
        import joblib
    except ImportError:
        return None, None

    return joblib.load(model_path), joblib.load(mlb_path)


def predict_with_local_finetune(
    model: Any,
    mlb: Any,
    scope: str,
    veris_id: str,
    veris_value: str,
    threshold: float = 0.50,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    if model is None or mlb is None:
        return []

    text = (
        f"capability_group: {scope}\n"
        f"veris_id: {veris_id}\n"
        f"veris_value: {veris_value}"
    )

    try:
        probabilities = model.predict_proba([text])[0]
    except Exception:
        return []

    scored = [
        (str(label), float(score))
        for label, score in zip(mlb.classes_, probabilities)
    ]

    scored.sort(key=lambda item: item[1], reverse=True)

    selected = [
        (attack_id, score)
        for attack_id, score in scored
        if score >= threshold
    ][:top_k]

    return selected


def make_mitre_mapping(
    attack_id: str,
    score: float,
    attack_metadata: Dict[str, Dict[str, Any]],
    method: str,
) -> Dict[str, Any]:
    technique_id, sub_technique_id = split_attack_id(attack_id)

    technique_meta = attack_metadata.get(technique_id, {})
    sub_meta = attack_metadata.get(sub_technique_id or "", {})

    confidence_label = "high" if score >= 0.75 else "medium" if score >= 0.45 else "low"

    return {
        "technique_id": technique_id,
        "technique_name": technique_meta.get("name", ""),
        "sub_technique_id": sub_technique_id,
        "sub_technique_name": sub_meta.get("name", "") if sub_technique_id else None,
        "tactic(s)": sub_meta.get("tactics") or technique_meta.get("tactics") or [],
        "mapping_type": "related_to",
        "confidence": confidence_label,
        "confidence_score": round(float(score), 4),
        "justification": (
            f"Mapping généré automatiquement par l'approche {method}. "
            f"La technique {attack_id} a été sélectionnée par le pipeline IA."
        ),
    }


def build_entry(
    method: str,
    scope: str,
    capability: Dict[str, Any],
    attack_metadata: Dict[str, Dict[str, Any]],
    prediction_index: Dict[str, Counter],
    finetune_model: Any = None,
    finetune_mlb: Any = None,
) -> Dict[str, Any]:
    veris_id = capability["veris_id"]
    veris_value = capability["veris_value"]

    predicted_scores: Dict[str, float] = {}

    if method == "FINE_TUNE":
        selected = predict_with_local_finetune(
            model=finetune_model,
            mlb=finetune_mlb,
            scope=scope,
            veris_id=veris_id,
            veris_value=veris_value,
            threshold=0.50,
            top_k=5,
        )

        for attack_id, score in selected:
            predicted_scores[attack_id] = score

    else:
        key = f"{scope}::{normalize_text(veris_id)}"
        counter = prediction_index.get(key, Counter())

        for attack_id, count in counter.items():
            predicted_scores[attack_id] = min(1.0, 0.50 + 0.10 * count)

    mitre_mappings = [
        make_mitre_mapping(
            attack_id=attack_id,
            score=score,
            attack_metadata=attack_metadata,
            method=method,
        )
        for attack_id, score in sorted(
            predicted_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    category = scope.split(".")[-1].capitalize()

    return {
        "veris_id": veris_id,
        "veris_category": category,
        "veris_label": veris_value,
        "no_mapping_found": len(mitre_mappings) == 0,
        "mitre_mappings": mitre_mappings,
        "ambiguous": len(mitre_mappings) > 1,
        "notes": (
            "Entrée générée par compatibilité avec le format veris_to_mitre attendu. "
            f"Expert reference observed ids: {capability.get('expert_attack_ids', [])}"
        ),
    }


def build_method_outputs(
    method: str,
    method_cfg: Dict[str, Any],
    capabilities_by_scope: Dict[str, List[Dict[str, Any]]],
    attack_metadata: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    prediction_file = choose_prediction_file(
        method_cfg["main_predictions"],
        method_cfg["fallback_predictions"],
    )

    prediction_index = build_incident_prediction_index(prediction_file)

    finetune_model = None
    finetune_mlb = None

    if method == "FINE_TUNE":
        finetune_model, finetune_mlb = load_finetune_model()

    result_dir = (
        OUTPUT_ROOT
        / method_cfg["result_dir"]
        / f"{REFERENCE_NAME}_{method}"
    )

    solution_dir = SOLUTION_ROOT / method_cfg["solution_dir"]

    result_dir.mkdir(parents=True, exist_ok=True)
    solution_dir.mkdir(parents=True, exist_ok=True)

    files_summary = []

    for scope in SCOPES:
        capabilities = capabilities_by_scope.get(scope, [])

        entries = [
            build_entry(
                method=method,
                scope=scope,
                capability=capability,
                attack_metadata=attack_metadata,
                prediction_index=prediction_index,
                finetune_model=finetune_model,
                finetune_mlb=finetune_mlb,
            )
            for capability in capabilities
        ]

        payload = {
            "metadata": {
                "veris_version": VERIS_VERSION,
                "mitre_attack_version": ATTACK_VERSION,
                "scope": scope,
                "reference": REFERENCE_NAME,
                "method": method,
                "description": method_cfg["description"],
                "source_prediction_file": str(prediction_file) if prediction_file else None,
            },
            "veris_to_mitre": entries,
        }

        result_file = result_dir / f"{scope}.json"
        solution_file = solution_dir / f"{scope}.json"

        write_json(result_file, payload)
        write_json(solution_file, payload)

        files_summary.append(
            {
                "scope": scope,
                "result_file": str(result_file),
                "solution_file": str(solution_file),
                "entries": len(entries),
                "mapped_entries": sum(1 for item in entries if not item["no_mapping_found"]),
            }
        )

    manifest = {
        "method": method,
        "reference": REFERENCE_NAME,
        "result_dir": str(result_dir),
        "solution_dir": str(solution_dir),
        "files": files_summary,
    }

    write_json(result_dir / "manifest.json", manifest)
    write_json(solution_dir / "manifest.json", manifest)

    return manifest


def validate_outputs() -> Dict[str, Any]:
    checks = []

    for method, cfg in METHODS.items():
        result_dir = OUTPUT_ROOT / cfg["result_dir"] / f"{REFERENCE_NAME}_{method}"
        solution_dir = SOLUTION_ROOT / cfg["solution_dir"]

        for base_dir in [result_dir, solution_dir]:
            for scope in SCOPES:
                path = base_dir / f"{scope}.json"
                exists = path.exists()

                checks.append(
                    {
                        "method": method,
                        "folder": str(base_dir),
                        "scope": scope,
                        "file": str(path),
                        "exists": exists,
                    }
                )

                if exists:
                    data = json.loads(path.read_text(encoding="utf-8"))

                    if "metadata" not in data or "veris_to_mitre" not in data:
                        checks[-1]["valid_schema"] = False
                    else:
                        checks[-1]["valid_schema"] = True

    return {
        "all_files_exist": all(item["exists"] for item in checks),
        "all_schema_valid": all(item.get("valid_schema", True) for item in checks),
        "checks": checks,
    }


def main() -> None:
    capabilities_by_scope = load_official_capabilities()
    attack_metadata = load_attack_metadata()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SOLUTION_ROOT.mkdir(parents=True, exist_ok=True)

    manifests = []

    for method, cfg in METHODS.items():
        manifest = build_method_outputs(
            method=method,
            method_cfg=cfg,
            capabilities_by_scope=capabilities_by_scope,
            attack_metadata=attack_metadata,
        )
        manifests.append(manifest)

    validation = validate_outputs()

    global_manifest = {
        "project": "Mapping automatique VERIS -> MITRE ATT&CK",
        "reference": REFERENCE_NAME,
        "veris_version": VERIS_VERSION,
        "mitre_attack_version": ATTACK_VERSION,
        "scopes": SCOPES,
        "methods": list(METHODS.keys()),
        "manifests": manifests,
        "validation": {
            "all_files_exist": validation["all_files_exist"],
            "all_schema_valid": validation["all_schema_valid"],
        },
    }

    write_json(OUTPUT_ROOT / "manifest_prof_exact.json", global_manifest)
    write_json(SOLUTION_ROOT / "manifest_prof_exact.json", global_manifest)

    print("OK : export exact format prof généré")
    print(f"Référence : {REFERENCE_NAME}")
    print(f"Dossier Resultat : {OUTPUT_ROOT}")
    print(f"Dossier Solution : {SOLUTION_ROOT}")
    print(f"Tous les fichiers existent : {validation['all_files_exist']}")
    print(f"Schéma valide : {validation['all_schema_valid']}")

    print("\nFichiers générés par méthode :")
    for manifest in manifests:
        print(f"- {manifest['method']} : {manifest['result_dir']}")
        for item in manifest["files"]:
            print(
                f"  {item['scope']} : "
                f"{item['entries']} entrées, "
                f"{item['mapped_entries']} mappings générés"
            )


if __name__ == "__main__":
    main()