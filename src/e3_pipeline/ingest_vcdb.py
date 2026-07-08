\
"""
Semaine 2 — Pipeline de données VCDB.

Ce script fait :
1. ingestion des fichiers JSON VCDB ;
2. extraction des champs VERIS utiles ;
3. normalisation dans une structure commune ;
4. export CSV et JSONL propres ;
5. journalisation des erreurs.

Exemples :
    python -m e3_pipeline.ingest_vcdb --limit 20
    python -m e3_pipeline.ingest_vcdb --vcdb-dir data/raw/VCDB/data/json/validated
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
from tqdm import tqdm

from e3_pipeline.schema import NormalizedIncident


DEFAULT_VCDB_DIR = Path("data/raw/VCDB/data/json/validated")
DEFAULT_CSV_OUT = Path("data/processed/incidents_clean.csv")
DEFAULT_JSONL_OUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_LOG_FILE = Path("logs/ingest_vcdb.log")


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
        force=True,
    )


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            return data
        logging.warning("Fichier ignoré, racine JSON non dictionnaire : %s", path)
        return None
    except Exception as exc:
        logging.exception("Erreur lecture JSON %s : %s", path, exc)
        return None


def get_nested(data: Dict[str, Any], keys: List[str]) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def first_non_empty(data: Dict[str, Any], paths: List[List[str]]) -> Optional[Any]:
    for path in paths:
        value = get_nested(data, path)
        if value not in (None, "", [], {}):
            return value
    return None


def stringify(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def find_text_candidates(obj: Any) -> List[str]:
    """
    Les fichiers VCDB ne sont pas tous identiques.
    Cette fonction cherche des textes narratifs possibles à partir des noms de clés.
    """
    candidates: List[str] = []
    interesting_keys = {
        "summary",
        "description",
        "note",
        "notes",
        "comment",
        "comments",
        "narrative",
        "analysis_notes",
        "incident_summary",
    }

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_lower = str(key).lower()
            if isinstance(value, str):
                text = value.strip()
                if len(text) >= 30 and any(k in key_lower for k in interesting_keys):
                    candidates.append(text)
            else:
                candidates.extend(find_text_candidates(value))

    elif isinstance(obj, list):
        for item in obj:
            candidates.extend(find_text_candidates(item))

    return candidates


def extract_leaf_paths(obj: Any, prefix: str = "") -> List[str]:
    """
    Transforme une branche VERIS en chemins lisibles.

    Exemple :
        {"social": {"vector": {"phishing": true}}}
    devient :
        ["social.vector.phishing"]
    """
    results: List[str] = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)

            if value is True:
                results.append(path)
            elif isinstance(value, (dict, list)):
                results.extend(extract_leaf_paths(value, path))
            elif isinstance(value, str) and value.strip():
                results.append(f"{path}:{value.strip()}")
            elif isinstance(value, (int, float)) and value:
                results.append(f"{path}:{value}")

    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and item.strip():
                results.append(f"{prefix}:{item.strip()}" if prefix else item.strip())
            elif isinstance(item, (dict, list)):
                results.extend(extract_leaf_paths(item, prefix))

    return sorted(set(results))


def normalize_incident(data: Dict[str, Any], source_file: Path) -> NormalizedIncident:
    incident_id = first_non_empty(
        data,
        [
            ["incident_id"],
            ["plus", "master_id"],
            ["plus", "victim_id"],
            ["security_incident"],
        ],
    )

    text = first_non_empty(
        data,
        [
            ["summary"],
            ["description"],
            ["plus", "analysis_notes"],
            ["plus", "notes"],
            ["notes"],
        ],
    )

    if not text:
        candidates = find_text_candidates(data)
        text = candidates[0] if candidates else ""

    year = first_non_empty(
        data,
        [
            ["timeline", "incident", "year"],
            ["timeline", "discovery", "year"],
            ["timeline", "notification", "year"],
        ],
    )

    return NormalizedIncident(
        incident_id=stringify(incident_id) or source_file.stem,
        incident_text=stringify(text),
        veris_actor=extract_leaf_paths(data.get("actor", {})),
        veris_action=extract_leaf_paths(data.get("action", {})),
        veris_asset=extract_leaf_paths(data.get("asset", {})),
        veris_attribute=extract_leaf_paths(data.get("attribute", {})),
        year=stringify(year),
        source_file=str(source_file),
    )


def iter_json_files(vcdb_dir: Path) -> Iterable[Path]:
    yield from sorted(vcdb_dir.rglob("*.json"))


def export_jsonl(rows: List[NormalizedIncident], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(row.model_dump_json() + "\n")


def export_csv(rows: List[NormalizedIncident], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_rows: List[Dict[str, Any]] = []
    for row in rows:
        item = row.model_dump()
        for key in ["veris_actor", "veris_action", "veris_asset", "veris_attribute"]:
            item[key] = json.dumps(item[key], ensure_ascii=False)
        csv_rows.append(item)

    pd.DataFrame(csv_rows).to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semaine 2 — ingestion et normalisation VCDB")
    parser.add_argument("--vcdb-dir", type=Path, default=DEFAULT_VCDB_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_JSONL_OUT)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_logging(args.log_file)

    if not args.vcdb_dir.exists():
        raise FileNotFoundError(
            f"Dossier VCDB introuvable : {args.vcdb_dir}\n"
            "Commande : git clone https://github.com/vz-risk/VCDB data/raw/VCDB"
        )

    files = list(iter_json_files(args.vcdb_dir))
    if args.limit is not None:
        files = files[: args.limit]

    rows: List[NormalizedIncident] = []
    logging.info("Début ingestion VCDB : %s fichiers", len(files))

    for path in tqdm(files, desc="Ingestion VCDB"):
        data = load_json(path)
        if data is None:
            continue

        try:
            rows.append(normalize_incident(data, path))
        except Exception as exc:
            logging.exception("Erreur normalisation %s : %s", path, exc)

    export_csv(rows, args.out_csv)
    export_jsonl(rows, args.out_jsonl)

    logging.info("Fin ingestion : %s incidents exportés", len(rows))
    print(f"OK : {len(rows)} incidents exportés")
    print(f"CSV   : {args.out_csv}")
    print(f"JSONL : {args.out_jsonl}")
    print(f"Logs  : {args.log_file}")


if __name__ == "__main__":
    main()
