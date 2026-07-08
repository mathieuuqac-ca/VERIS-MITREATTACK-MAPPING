\
"""
Semaine 5 — Construction de requêtes few-shot.

Prend les exemples similaires récupérés par example_retriever.py
et construit des prompts few-shot prêts à être utilisés avec un LLM.

Usage :
    python -m e3_pipeline.build_few_shot_requests --limit 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_RETRIEVED = Path("outputs/retrieved_examples.jsonl")
DEFAULT_TEMPLATE = Path("prompts/few_shot_prompt.txt")
DEFAULT_OUTPUT = Path("outputs/few_shot_requests.jsonl")


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_examples(examples: List[Dict[str, Any]]) -> str:
    if not examples:
        return "Aucun exemple similaire disponible."

    blocks = []
    for idx, ex in enumerate(examples, start=1):
        block = {
            "example_number": idx,
            "incident_id": ex.get("incident_id", ""),
            "incident_text": ex.get("incident_text", ""),
            "veris_actor": ex.get("veris_actor", []),
            "veris_action": ex.get("veris_action", []),
            "veris_asset": ex.get("veris_asset", []),
            "veris_attribute": ex.get("veris_attribute", []),
            "similarity": ex.get("similarity", 0.0),
        }
        blocks.append(json.dumps(block, ensure_ascii=False, indent=2))

    return "\n\n".join(blocks)


def build_prompt(template: str, row: Dict[str, Any]) -> str:
    query = {
        "incident_id": row.get("query_incident_id", ""),
        "incident_text": row.get("query_text", ""),
        "veris_action": row.get("query_veris_action", []),
    }
    examples_text = format_examples(row.get("examples", []))

    return (
        template
        .replace("{{examples}}", examples_text)
        .replace("{{incident}}", json.dumps(query, ensure_ascii=False, indent=2))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Construction des requêtes few-shot")
    parser.add_argument("--retrieved", type=Path, default=DEFAULT_RETRIEVED)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.retrieved.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {args.retrieved}\n"
            "Lancez d'abord : python -m e3_pipeline.example_retriever --top-k 3 --limit 20"
        )

    template = args.template.read_text(encoding="utf-8")
    rows = read_jsonl(args.retrieved, args.limit)

    output_rows = []
    for row in rows:
        prompt = build_prompt(template, row)
        output_rows.append(
            {
                "incident_id": row.get("query_incident_id", ""),
                "prompt_type": "few-shot-similarity",
                "example_count": len(row.get("examples", [])),
                "prompt": prompt,
            }
        )

    write_jsonl(args.output, output_rows)

    print(f"OK : {len(output_rows)} requêtes few-shot générées")
    print(f"Sortie : {args.output}")


if __name__ == "__main__":
    main()
