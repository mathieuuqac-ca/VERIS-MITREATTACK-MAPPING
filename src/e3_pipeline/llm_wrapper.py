"""
Semaine 4 — Wrapper API LLM.

Ce script fait :
1. lecture du JSONL propre produit en semaine 2 ;
2. construction du prompt ;
3. appel API LLM via Together AI ;
4. gestion du rate limiting simple avec délai entre appels ;
5. retries automatiques en cas d'erreur temporaire ;
6. extraction/parsing JSON ;
7. validation de la structure de sortie ;
8. export des prédictions en JSONL.

Mode test sans API :
    python -m e3_pipeline.llm_wrapper --mock --limit 5

Mode API Together :
    python -m e3_pipeline.llm_wrapper --limit 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

from e3_pipeline.schema import LLMMappingResult


DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_OUTPUT = Path("outputs/predictions_zero_shot.jsonl")
DEFAULT_LOG_FILE = Path("logs/llm_wrapper.log")
DEFAULT_PROMPT_FILE = Path("prompts/zero_shot_prompt.txt")


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
        force=True,
    )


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


def load_prompt_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_prompt(template: str, incident: Dict[str, Any]) -> str:
    incident_for_prompt = {
        "incident_id": incident.get("incident_id"),
        "incident_text": incident.get("incident_text"),
        "veris_actor": incident.get("veris_actor"),
        "veris_action": incident.get("veris_action"),
        "veris_asset": incident.get("veris_asset"),
        "veris_attribute": incident.get("veris_attribute"),
    }

    incident_json = json.dumps(incident_for_prompt, ensure_ascii=False, indent=2)

    # Important : on remplace uniquement {incident}
    # pour ne pas casser les accolades JSON présentes dans le prompt.
    return template.replace("{incident}", incident_json)


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Le modèle peut parfois ajouter du texte autour du JSON.
    On tente donc d'extraire le premier objet JSON complet.
    """

    if not text:
        raise ValueError("Réponse vide du modèle")

    cleaned = text.strip()

    # Enlève les blocs markdown éventuels.
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Recherche le premier objet JSON dans la réponse.
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("Aucun objet JSON trouvé dans la réponse du modèle")

    return json.loads(match.group(0))


def ensure_string_list(value: Any) -> List[str]:
    """
    Normalise une valeur en liste de chaînes.
    Utile si le LLM renvoie parfois une chaîne au lieu d'une liste.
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

        # Accepte T1190;T1078 ou T1190,T1078
        parts = re.split(r"[;,|]", text)
        return [part.strip() for part in parts if part.strip()]

    return [str(value).strip()]


def normalize_attack_ids(ids: Any) -> List[str]:
    """
    Garde uniquement les IDs ATT&CK de type Txxxx ou Txxxx.xxx.
    """
    values = ensure_string_list(ids)
    cleaned: List[str] = []

    for value in values:
        value = value.upper().strip()
        match = re.match(r"^T\d{4}(?:\.\d{3})?$", value)
        if match:
            cleaned.append(value)

    return sorted(set(cleaned))


def sanitize_llm_json(data: Dict[str, Any], incident_id: str) -> Dict[str, Any]:
    """
    Rend la réponse du LLM compatible avec le schéma attendu.
    """
    predicted_attack_ids = normalize_attack_ids(data.get("predicted_attack_ids", []))
    matched_veris_fields = ensure_string_list(data.get("matched_veris_fields", []))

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
        "matched_veris_fields": matched_veris_fields,
    }


def mock_llm_response(incident: Dict[str, Any]) -> str:
    """
    Simule une réponse LLM pour vérifier le pipeline sans clé API.
    """
    incident_id = str(incident.get("incident_id", "unknown"))
    actions = incident.get("veris_action", [])

    if isinstance(actions, str):
        try:
            actions = json.loads(actions)
        except json.JSONDecodeError:
            actions = [actions]

    joined = " ".join(str(action) for action in actions).lower()

    predicted_attack_ids: List[str] = []
    confidence = 0.15
    justification = "Réponse simulée : aucune technique évidente détectée."

    if "phishing" in joined or "social" in joined:
        predicted_attack_ids = ["T1566"]
        confidence = 0.60
        justification = "Réponse simulée : les champs VERIS mentionnent du social engineering/phishing."

    if "exploit vuln" in joined or "web application" in joined:
        predicted_attack_ids = ["T1190"]
        confidence = 0.60
        justification = "Réponse simulée : les champs VERIS mentionnent une exploitation ou une application web."

    if "brute force" in joined:
        predicted_attack_ids = ["T1110", "T1078"]
        confidence = 0.65
        justification = "Réponse simulée : les champs VERIS mentionnent du brute force ou un mot de passe faible."

    return json.dumps(
        {
            "incident_id": incident_id,
            "predicted_attack_ids": predicted_attack_ids,
            "confidence": confidence,
            "justification": justification,
            "matched_veris_fields": actions[:5],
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
        raise RuntimeError("TOGETHER_API_KEY manquante. Configurez .env ou utilisez --mock")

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
                    "Tu dois mapper des incidents VERIS/VCDB vers des techniques MITRE ATT&CK. "
                    "Tu dois répondre uniquement avec un objet JSON valide, sans markdown, sans texte autour."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    return response.choices[0].message.content or ""


def parse_and_validate(raw_response: str, incident_id: str) -> Dict[str, Any]:
    try:
        data = extract_json_object(raw_response)
        data = sanitize_llm_json(data, incident_id)
        result = LLMMappingResult(**data)
        return result.model_dump()

    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        logging.exception("Réponse invalide pour incident %s : %s", incident_id, exc)
        return {
            "incident_id": incident_id,
            "predicted_attack_ids": [],
            "confidence": 0.0,
            "justification": "Réponse invalide ou non conforme au schéma JSON attendu.",
            "matched_veris_fields": [],
            "raw_response": raw_response,
            "error": str(exc),
        }


def main() -> None:
    # Important : charger .env avant de lire TOGETHER_MODEL / TOGETHER_API_KEY.
    load_dotenv()

    parser = argparse.ArgumentParser(description="Semaine 4 — wrapper API LLM")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--limit", type=int, default=None)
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
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    setup_logging(args.log_file)

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier d'entrée introuvable : {args.input}\n"
            "Lancez d'abord : python -m e3_pipeline.ingest_vcdb --limit 20"
        )

    if args.output.exists():
        args.output.unlink()

    incidents = read_jsonl(args.input, args.limit)
    prompt_template = load_prompt_template(args.prompt_file)

    logging.info("Début wrapper API : %s incidents", len(incidents))
    logging.info("Mode mock : %s", args.mock)
    logging.info("Modèle utilisé : %s", args.model)

    for incident in tqdm(incidents, desc="Wrapper LLM"):
        incident_id = str(incident.get("incident_id", "unknown"))
        prompt = build_prompt(prompt_template, incident)

        try:
            if args.mock:
                raw_response = mock_llm_response(incident)
            else:
                raw_response = call_together_api(prompt, args.model)
                time.sleep(args.delay)

            parsed = parse_and_validate(raw_response, incident_id)
            append_jsonl(args.output, parsed)

        except Exception as exc:
            logging.exception("Erreur pendant le traitement de %s : %s", incident_id, exc)
            append_jsonl(
                args.output,
                {
                    "incident_id": incident_id,
                    "predicted_attack_ids": [],
                    "confidence": 0.0,
                    "justification": "Erreur pendant l'appel API ou le parsing.",
                    "matched_veris_fields": [],
                    "error": str(exc),
                },
            )

    logging.info("Fin wrapper API")
    print(f"OK : {len(incidents)} incidents traités")
    print(f"Sortie : {args.output}")
    print(f"Logs   : {args.log_file}")


if __name__ == "__main__":
    main()