\
"""
Semaine 7 — Récupération des données MITRE ATT&CK STIX.

Objectif E3 :
- récupérer le fichier Enterprise ATT&CK au format STIX/JSON ;
- le stocker localement pour construire la base vectorielle.

Usage :
    python -m e3_pipeline.fetch_attack_stix

Remarque :
- Le script télécharge depuis le dépôt public mitre-attack/attack-stix-data.
- Si le fichier existe déjà, il n'est pas retéléchargé sauf avec --force.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests


DEFAULT_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"
DEFAULT_OUTPUT = Path("data/raw/attack/enterprise-attack.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharger Enterprise ATT&CK STIX JSON")
    parser.add_argument("--url", type=str, default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"OK : fichier déjà présent : {args.output}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Téléchargement : {args.url}")
    response = requests.get(args.url, timeout=120)
    response.raise_for_status()

    args.output.write_bytes(response.content)
    print(f"OK : fichier écrit : {args.output}")
    print(f"Taille : {args.output.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
