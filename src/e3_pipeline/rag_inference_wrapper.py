"""
Semaine 7 — Intégration RAG dans le pipeline d'inférence.

Objectif E3 :
- récupérer des candidats ATT&CK depuis la base vectorielle ;
- injecter ces candidats dans le prompt ;
- produire une sortie d'inférence structurée ;
- utiliser soit un mode mock, soit une vraie API Together AI.

Mode mock pour valider la chaîne sans API :
    python -m e3_pipeline.rag_inference_wrapper --mock --limit 5

Mode API Together réel :
    python -m e3_pipeline.rag_inference_wrapper --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

from e3_pipeline.attack_rag_retriever import AttackRagRetriever, incident_to_query_text


DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_STORE_DIR = Path("outputs/rag/attack_vector_store")
DEFAULT_PROMPT = Path("prompts/rag_prompt.txt")
DEFAULT_OUTPUT_MOCK = Path("outputs/rag/rag_predictions_mock.jsonl")
DEFAULT_OUTPUT_API = Path("outputs/rag/rag_predictions_api.jsonl")


class RagPrediction(BaseModel):
    incident_id: str
    predicted_attack_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    justification: str
    retrieved_candidates_used: List[str] = Field(default_factory=list)


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

            if limit is not None and len(rows) >= limit:
                break

    return rows


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def candidates_to_prompt(candidates: List[Dict[str, Any]]) -> str:
    compact = []

    for cand in candidates:
        compact.append(
            {
                "attack_id": cand.get("attack_id", ""),
                "attack_name": cand.get("attack_name", ""),
                "score": cand.get("score", 0.0),
                "tactics": cand.get("tactics", []),
                "description": str(cand.get("description", ""))[:1200],
            }
        )

    return json.dumps(compact, ensure_ascii=False, indent=2)


def build_prompt(template: str, incident: Dict[str, Any], candidates: List[Dict[str, Any]]) -> str:
    incident_payload = {
        "incident_id": incident.get("incident_id", ""),
        "incident_text": incident.get("incident_text", ""),
        "veris_actor": incident.get("veris_actor", []),
        "veris_action": incident.get("veris_action", []),
        "veris_asset": incident.get("veris_asset", []),
        "veris_attribute": incident.get("veris_attribute", []),
    }

    return (
        template
        .replace("{{incident}}", json.dumps(incident_payload, ensure_ascii=False, indent=2))
        .replace("{{candidates}}", candidates_to_prompt(candidates))
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Le modèle peut parfois ajouter du texte autour du JSON.
    On tente donc d'extraire le premier objet JSON complet.
    """

    if not text:
        raise ValueError("Réponse vide du modèle")

    cleaned = text.strip()

    # Supprime les blocs markdown éventuels : ```json ... ```
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("Aucun JSON trouvé dans la réponse du modèle")

    return json.loads(match.group(0))


def ensure_string_list(value: Any) -> List[str]:
    """
    Normalise une valeur en liste de chaînes.
    """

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

        parts = re.split(r"[;,|]", text)
        return [part.strip() for part in parts if part.strip()]

    return [str(value).strip()]


def normalize_attack_ids(ids: Any) -> List[str]:
    """
    Garde uniquement les IDs MITRE ATT&CK de type Txxxx ou Txxxx.xxx.
    """

    values = ensure_string_list(ids)
    cleaned: List[str] = []

    for value in values:
        value = value.upper().strip()

        if re.match(r"^T\d{4}(?:\.\d{3})?$", value):
            cleaned.append(value)

    return sorted(set(cleaned))


def sanitize_prediction_json(data: Dict[str, Any], incident_id: str) -> Dict[str, Any]:
    """
    Rend la réponse du modèle compatible avec le schéma attendu.
    """

    predicted_attack_ids = normalize_attack_ids(data.get("predicted_attack_ids", []))

    retrieved_candidates_used = ensure_string_list(
        data.get("retrieved_candidates_used", data.get("candidates_used", []))
    )

    confidence = data.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))

    justification = data.get("justification", "")
    if not isinstance(justification, str):
        justification = json.dumps(justification, ensure_ascii=False)

    return {
        "incident_id": str(data.get("incident_id") or incident_id),
        "predicted_attack_ids": predicted_attack_ids,
        "confidence": confidence,
        "justification": justification,
        "retrieved_candidates_used": retrieved_candidates_used,
    }


def mock_rag_response(incident: Dict[str, Any], candidates: List[Dict[str, Any]]) -> str:
    """
    Simule une prédiction RAG :
    on prend le meilleur candidat si son score est non nul.
    Cela sert à valider la chaîne RAG sans API.
    """

    used: List[str] = []
    predicted: List[str] = []
    confidence = 0.2
    justification = "Mock RAG : aucun candidat suffisamment clair."

    if candidates:
        best = candidates[0]
        best_attack_id = str(best.get("attack_id", ""))

        used = [best_attack_id]

        if float(best.get("score", 0) or 0) > 0:
            predicted = [best_attack_id]
            confidence = min(0.85, 0.35 + float(best.get("score", 0) or 0))
            justification = (
                f"Mock RAG : le candidat le plus proche est {best.get('attack_id')} "
                f"({best.get('attack_name')}) avec score {best.get('score')}."
            )

    return json.dumps(
        {
            "incident_id": incident.get("incident_id", ""),
            "predicted_attack_ids": predicted,
            "confidence": round(confidence, 4),
            "justification": justification,
            "retrieved_candidates_used": used,
        },
        ensure_ascii=False,
    )


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(int(os.environ.get("LLM_MAX_RETRIES", "3"))),
    wait=wait_exponential(multiplier=2, min=2, max=30),
)
def call_together_api(prompt: str, model: str) -> str:
    """
    Appel Together AI via API compatible OpenAI.
    """

    from openai import OpenAI

    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        raise RuntimeError("TOGETHER_API_KEY manquante. Utilisez --mock ou configurez .env")

    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("TOGETHER_BASE_URL", "https://api.together.ai/v1"),
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un analyste CTI expert VERIS et MITRE ATT&CK. "
                    "Tu dois mapper un incident VERIS/VCDB vers des techniques MITRE ATT&CK. "
                    "Tu dois utiliser uniquement les candidats ATT&CK fournis dans le contexte RAG si possible. "
                    "Tu dois répondre uniquement avec un objet JSON valide, sans markdown et sans texte autour. "
                    "Le JSON doit contenir exactement ces champs : "
                    "incident_id, predicted_attack_ids, confidence, justification, retrieved_candidates_used."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    return response.choices[0].message.content or ""


def parse_prediction(raw: str, incident_id: str) -> Dict[str, Any]:
    try:
        data = extract_json_object(raw)
        data = sanitize_prediction_json(data, incident_id)
        return RagPrediction(**data).model_dump()

    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        return {
            "incident_id": incident_id,
            "predicted_attack_ids": [],
            "confidence": 0.0,
            "justification": "Réponse RAG invalide ou non conforme au schéma JSON attendu.",
            "retrieved_candidates_used": [],
            "raw_response": raw,
            "error": str(exc),
        }


def main() -> None:
    # Important : charger .env avant de lire TOGETHER_MODEL / TOGETHER_API_KEY
    load_dotenv()

    parser = argparse.ArgumentParser(description="Pipeline inférence RAG")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("TOGETHER_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=float(os.environ.get("LLM_REQUEST_DELAY_SECONDS", "1.0")),
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = DEFAULT_OUTPUT_MOCK if args.mock else DEFAULT_OUTPUT_API

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier d'entrée introuvable : {args.input}\n"
            "Lancez d'abord : python -m e3_pipeline.ingest_vcdb --limit 20"
        )

    if not args.store_dir.exists():
        raise FileNotFoundError(
            f"Base vectorielle RAG introuvable : {args.store_dir}\n"
            "Lancez d'abord : python -m e3_pipeline.build_attack_vector_store --backend sklearn"
        )

    if not args.prompt.exists():
        raise FileNotFoundError(f"Prompt RAG introuvable : {args.prompt}")

    if args.output.exists():
        args.output.unlink()

    incidents = read_jsonl(args.input, limit=args.limit)
    template = args.prompt.read_text(encoding="utf-8")
    retriever = AttackRagRetriever(args.store_dir)

    for incident in tqdm(incidents, desc="RAG inference"):
        incident_id = str(incident.get("incident_id", ""))

        query_text = incident_to_query_text(incident)
        candidates = retriever.retrieve(query_text, top_k=args.top_k)
        prompt = build_prompt(template, incident, candidates)

        try:
            if args.mock:
                raw = mock_rag_response(incident, candidates)
            else:
                raw = call_together_api(prompt, args.model)
                time.sleep(args.delay)

            parsed = parse_prediction(raw, incident_id)

        except Exception as exc:
            parsed = {
                "incident_id": incident_id,
                "predicted_attack_ids": [],
                "confidence": 0.0,
                "justification": "Erreur pendant l'appel API RAG ou le parsing.",
                "retrieved_candidates_used": [],
                "error": str(exc),
            }

        parsed["retrieved_candidates"] = [
            {
                "attack_id": c.get("attack_id"),
                "attack_name": c.get("attack_name"),
                "score": c.get("score"),
            }
            for c in candidates
        ]

        append_jsonl(args.output, parsed)

    print(f"OK : {len(incidents)} incidents traités avec RAG")
    print(f"Sortie : {args.output}")
    print(f"Mode mock : {args.mock}")
    print(f"Modèle : {args.model}")


if __name__ == "__main__":
    main()