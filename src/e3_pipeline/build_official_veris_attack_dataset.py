"""
Extraction du mapping expert officiel VERIS -> MITRE ATT&CK.

Objectif :
- lire récursivement les fichiers du dépôt CTID attack_to_veris ;
- extraire les couples VERIS -> ATT&CK ;
- produire un dataset officiel exploitable pour :
    1. comparaison expert complète ;
    2. entraînement FINE_TUNE ;
    3. export JSON veris_to_mitre.

Commande :
    python -m e3_pipeline.build_official_veris_attack_dataset
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set


DEFAULT_INPUT_DIR = Path("data/raw/attack_to_veris/mappings/veris-1.3.7")
DEFAULT_OUTPUT_JSONL = Path("data/processed/official_veris_attack_mapping.jsonl")
DEFAULT_OUTPUT_CSV = Path("data/processed/official_veris_attack_mapping.csv")


ATTACK_ID_RE = re.compile(r"T\d{4}(?:\.\d{3})?")
VERIS_HINT_RE = re.compile(
    r"(actor|action|asset|attribute|victim|impact|discovery|timeline|security_incident|plus)\.[A-Za-z0-9_.:\-/ ]+",
    re.IGNORECASE,
)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def flatten_json(obj: Any) -> Iterable[Any]:
    yield obj

    if isinstance(obj, dict):
        for value in obj.values():
            yield from flatten_json(value)

    elif isinstance(obj, list):
        for item in obj:
            yield from flatten_json(item)


def collect_strings(obj: Any) -> List[str]:
    strings: List[str] = []

    for item in flatten_json(obj):
        if isinstance(item, str):
            strings.append(item)

    return strings


def extract_attack_ids(strings: List[str]) -> List[str]:
    ids: Set[str] = set()

    for text in strings:
        for match in ATTACK_ID_RE.findall(text):
            ids.add(match.upper())

    return sorted(ids)


def extract_veris_values(strings: List[str]) -> List[str]:
    values: Set[str] = set()

    for text in strings:
        for match in VERIS_HINT_RE.findall(text):
            # Le regex avec groupes retourne seulement le groupe.
            # On refait une recherche complète ici.
            pass

    for text in strings:
        for match in re.finditer(
            r"(?:actor|action|asset|attribute|victim|impact|discovery|timeline|security_incident|plus)\.[A-Za-z0-9_.:\-/ ]+",
            text,
            flags=re.IGNORECASE,
        ):
            value = match.group(0).strip().rstrip(".,;)")
            values.add(value)

    return sorted(values)


def infer_capability_group(veris_value: str) -> str:
    first = veris_value.split(".", 1)[0].lower()

    if first in {"actor", "action", "asset", "attribute", "victim", "impact"}:
        return first

    if first == "discovery":
        return "discovery_method"

    return "other"


def extract_mappings_from_file(path: Path) -> List[Dict[str, Any]]:
    try:
        data = read_json(path)
    except Exception:
        return []

    strings = collect_strings(data)
    attack_ids = extract_attack_ids(strings)
    veris_values = extract_veris_values(strings)

    rows: List[Dict[str, Any]] = []

    if not attack_ids or not veris_values:
        return rows

    for veris_value in veris_values:
        rows.append(
            {
                "veris_id": veris_value,
                "veris_value": veris_value,
                "capability_group": infer_capability_group(veris_value),
                "attack_ids": attack_ids,
                "source_file": str(path),
            }
        )

    return rows


def merge_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        key = row["veris_id"]

        if key not in buckets:
            buckets[key] = {
                "veris_id": row["veris_id"],
                "veris_value": row["veris_value"],
                "capability_group": row["capability_group"],
                "attack_ids": set(),
                "source_files": set(),
            }

        buckets[key]["attack_ids"].update(row["attack_ids"])
        buckets[key]["source_files"].add(row["source_file"])

    merged = []

    for item in buckets.values():
        merged.append(
            {
                "veris_id": item["veris_id"],
                "veris_value": item["veris_value"],
                "capability_group": item["capability_group"],
                "attack_ids": sorted(item["attack_ids"]),
                "source_files": sorted(item["source_files"]),
            }
        )

    merged.sort(key=lambda row: (row["capability_group"], row["veris_id"]))

    return merged


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "veris_id",
                "veris_value",
                "capability_group",
                "attack_ids",
                "source_files",
            ],
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "veris_id": row["veris_id"],
                    "veris_value": row["veris_value"],
                    "capability_group": row["capability_group"],
                    "attack_ids": ";".join(row["attack_ids"]),
                    "source_files": ";".join(row["source_files"]),
                }
            )


def main() -> None:
    if not DEFAULT_INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Dossier officiel introuvable : {DEFAULT_INPUT_DIR}\n"
            "Lance d'abord : git clone https://github.com/center-for-threat-informed-defense/attack_to_veris data/raw/attack_to_veris"
        )

    json_files = list(DEFAULT_INPUT_DIR.rglob("*.json"))

    all_rows: List[Dict[str, Any]] = []

    for path in json_files:
        all_rows.extend(extract_mappings_from_file(path))

    merged = merge_rows(all_rows)

    write_jsonl(DEFAULT_OUTPUT_JSONL, merged)
    write_csv(DEFAULT_OUTPUT_CSV, merged)

    groups = defaultdict(int)
    for row in merged:
        groups[row["capability_group"]] += 1

    print("OK : mapping officiel extrait")
    print(f"Fichiers JSON lus : {len(json_files)}")
    print(f"Mappings VERIS extraits : {len(merged)}")
    print(f"JSONL : {DEFAULT_OUTPUT_JSONL}")
    print(f"CSV   : {DEFAULT_OUTPUT_CSV}")
    print("Répartition :")
    for group, count in sorted(groups.items()):
        print(f"- {group}: {count}")


if __name__ == "__main__":
    main()