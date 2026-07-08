\
"""
Semaine 5 — Récupération automatique d'exemples par similarité.

Objectif E3 :
- récupérer automatiquement des exemples similaires depuis l'ensemble d'entraînement ;
- produire un fichier exploitable par E1 pour les prompts few-shot ;
- journaliser l'expérience localement et optionnellement avec MLflow.

Méthode :
- TF-IDF sur le texte incident + champs VERIS ;
- similarité cosinus ;
- sélection des top-k exemples similaires.

Exemples :
    python -m e3_pipeline.example_retriever --top-k 3 --limit 20
    python -m e3_pipeline.example_retriever --top-k 3 --limit 20 --mlflow
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from e3_pipeline.experiment_tracker import ExperimentTracker


DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_TRAIN = Path("data/processed/incidents_clean.jsonl")
DEFAULT_OUTPUT = Path("outputs/retrieved_examples.jsonl")
DEFAULT_SUMMARY = Path("outputs/retrieved_examples_summary.csv")
DEFAULT_LOG_FILE = Path("logs/example_retriever.log")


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


def dump_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
        return [value]
    return [str(value)]


def incident_to_text(row: Dict[str, Any]) -> str:
    parts = [
        str(row.get("incident_text", "")),
        "ACTOR " + " ".join(ensure_list(row.get("veris_actor"))),
        "ACTION " + " ".join(ensure_list(row.get("veris_action"))),
        "ASSET " + " ".join(ensure_list(row.get("veris_asset"))),
        "ATTRIBUTE " + " ".join(ensure_list(row.get("veris_attribute"))),
        "YEAR " + str(row.get("year", "")),
    ]
    return "\n".join(part for part in parts if part.strip())


def compact_example(row: Dict[str, Any], score: float) -> Dict[str, Any]:
    return {
        "incident_id": row.get("incident_id", ""),
        "similarity": round(float(score), 4),
        "incident_text": row.get("incident_text", ""),
        "veris_actor": ensure_list(row.get("veris_actor")),
        "veris_action": ensure_list(row.get("veris_action")),
        "veris_asset": ensure_list(row.get("veris_asset")),
        "veris_attribute": ensure_list(row.get("veris_attribute")),
        "year": row.get("year", ""),
        "source_file": row.get("source_file", ""),
    }


def retrieve_examples(
    queries: List[Dict[str, Any]],
    train_rows: List[Dict[str, Any]],
    top_k: int,
    min_score: float,
    exclude_same_id: bool = True,
) -> List[Dict[str, Any]]:
    train_texts = [incident_to_text(row) for row in train_rows]
    query_texts = [incident_to_text(row) for row in queries]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=50000,
    )

    train_matrix = vectorizer.fit_transform(train_texts)
    query_matrix = vectorizer.transform(query_texts)
    similarities = cosine_similarity(query_matrix, train_matrix)

    output_rows: List[Dict[str, Any]] = []

    for query_index, query in enumerate(tqdm(queries, desc="Récupération exemples")):
        scores = similarities[query_index]
        ranked_indices = scores.argsort()[::-1]

        examples = []
        for idx in ranked_indices:
            score = float(scores[idx])
            candidate = train_rows[int(idx)]

            if score < min_score:
                continue

            if exclude_same_id and str(candidate.get("incident_id")) == str(query.get("incident_id")):
                continue

            examples.append(compact_example(candidate, score))

            if len(examples) >= top_k:
                break

        output_rows.append(
            {
                "query_incident_id": query.get("incident_id", ""),
                "query_text": query.get("incident_text", ""),
                "query_veris_action": ensure_list(query.get("veris_action")),
                "top_k": top_k,
                "examples": examples,
            }
        )

    return output_rows


def write_summary_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []

    for row in rows:
        query_id = row.get("query_incident_id", "")
        examples = row.get("examples", [])
        if not examples:
            flat_rows.append(
                {
                    "query_incident_id": query_id,
                    "rank": "",
                    "example_incident_id": "",
                    "similarity": "",
                    "example_text": "",
                    "example_veris_action": "",
                }
            )
            continue

        for rank, example in enumerate(examples, start=1):
            flat_rows.append(
                {
                    "query_incident_id": query_id,
                    "rank": rank,
                    "example_incident_id": example.get("incident_id", ""),
                    "similarity": example.get("similarity", ""),
                    "example_text": example.get("incident_text", ""),
                    "example_veris_action": json.dumps(
                        example.get("veris_action", []),
                        ensure_ascii=False,
                    ),
                }
            )

    pd.DataFrame(flat_rows).to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def compute_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    example_counts = [len(row.get("examples", [])) for row in rows]
    top1_scores = []
    all_scores = []

    for row in rows:
        examples = row.get("examples", [])
        if examples:
            top1_scores.append(float(examples[0].get("similarity", 0.0)))
            all_scores.extend(float(ex.get("similarity", 0.0)) for ex in examples)

    return {
        "query_count": len(rows),
        "queries_with_at_least_one_example": sum(1 for count in example_counts if count > 0),
        "avg_examples_per_query": round(mean(example_counts), 4) if example_counts else 0,
        "avg_top1_similarity": round(mean(top1_scores), 4) if top1_scores else 0,
        "avg_all_similarity": round(mean(all_scores), 4) if all_scores else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Semaine 5 — récupération d'exemples similaires")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Incidents requêtes")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="Ensemble d'entraînement")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Limiter les requêtes")
    parser.add_argument("--train-limit", type=int, default=None, help="Limiter l'ensemble train")
    parser.add_argument("--mlflow", action="store_true", help="Journaliser aussi dans MLflow")
    args = parser.parse_args()

    setup_logging(args.log_file)

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {args.input}\n"
            "Lancez d'abord : python -m e3_pipeline.ingest_vcdb --limit 20"
        )

    if not args.train.exists():
        raise FileNotFoundError(f"Fichier train introuvable : {args.train}")

    tracker = ExperimentTracker(
        experiment_name="week5_similarity_retrieval",
        use_mlflow=args.mlflow,
    )

    tracker.log_params(
        {
            "input": str(args.input),
            "train": str(args.train),
            "top_k": args.top_k,
            "min_score": args.min_score,
            "limit": args.limit,
            "train_limit": args.train_limit,
            "method": "TF-IDF + cosine_similarity",
        }
    )

    queries = read_jsonl(args.input, limit=args.limit)
    train_rows = read_jsonl(args.train, limit=args.train_limit)

    logging.info("Début récupération exemples : %s requêtes / %s train", len(queries), len(train_rows))

    results = retrieve_examples(
        queries=queries,
        train_rows=train_rows,
        top_k=args.top_k,
        min_score=args.min_score,
    )

    dump_jsonl(args.output, results)
    write_summary_csv(results, args.summary)

    metrics = compute_metrics(results)
    tracker.log_metrics(metrics)
    tracker.log_artifact(args.output)
    tracker.log_artifact(args.summary)
    tracker.finish()

    logging.info("Fin récupération exemples")
    print(f"OK : {len(results)} requêtes traitées")
    print(f"Sortie JSONL : {args.output}")
    print(f"Résumé CSV   : {args.summary}")
    print(f"Logs         : {args.log_file}")
    print(f"Expérience   : {tracker.run_dir}")
    print("Métriques    :", json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
