\
"""
Semaine 7 — Récupération RAG de techniques ATT&CK.

Objectif E3 :
- charger la base vectorielle ATT&CK ;
- récupérer les k techniques les plus proches d'une requête ;
- générer un fichier de candidats pour le pipeline d'inférence.

Usage :
    python -m e3_pipeline.attack_rag_retriever --query "phishing email credential theft"
    python -m e3_pipeline.attack_rag_retriever --input data/processed/incidents_clean.jsonl --limit 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from tqdm import tqdm


DEFAULT_STORE_DIR = Path("outputs/rag/attack_vector_store")
DEFAULT_INPUT = Path("data/processed/incidents_clean.jsonl")
DEFAULT_OUTPUT = Path("outputs/rag/rag_candidates.jsonl")
DEFAULT_SUMMARY = Path("outputs/rag/rag_candidates_summary.csv")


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


def incident_to_query_text(row: Dict[str, Any]) -> str:
    parts = [
        str(row.get("incident_text", "")),
        "VERIS actor: " + " ".join(ensure_list(row.get("veris_actor"))),
        "VERIS action: " + " ".join(ensure_list(row.get("veris_action"))),
        "VERIS asset: " + " ".join(ensure_list(row.get("veris_asset"))),
        "VERIS attribute: " + " ".join(ensure_list(row.get("veris_attribute"))),
    ]
    return "\n".join(part for part in parts if part.strip())


class AttackRagRetriever:
    def __init__(self, store_dir: Path = DEFAULT_STORE_DIR) -> None:
        self.store_dir = store_dir
        manifest_path = store_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest introuvable : {manifest_path}\n"
                "Lancez d'abord : python -m e3_pipeline.build_attack_vector_store"
            )

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.backend = self.manifest.get("backend", "sklearn")
        self.metadata = read_jsonl(store_dir / "metadata.jsonl")

        self.vectorizer = joblib.load(store_dir / self.manifest["vectorizer"])

        if self.backend == "faiss":
            try:
                import faiss  # type: ignore
            except Exception as exc:
                raise RuntimeError("FAISS est requis pour charger ce store.") from exc
            self.faiss = faiss
            self.index = faiss.read_index(str(store_dir / self.manifest["index"]))
            self.matrix = None
        else:
            self.faiss = None
            self.index = None
            self.matrix = joblib.load(store_dir / self.manifest["matrix"])

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.0) -> List[Dict[str, Any]]:
        query_vector = self.vectorizer.transform([query])
        query_vector = normalize(query_vector, norm="l2", axis=1)

        if self.backend == "faiss":
            dense = query_vector.astype(np.float32).toarray()
            scores, indices = self.index.search(dense, top_k)
            pairs = [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0])]
        else:
            scores = cosine_similarity(query_vector, self.matrix)[0]
            ranked = scores.argsort()[::-1][:top_k]
            pairs = [(int(idx), float(scores[idx])) for idx in ranked]

        results = []
        for idx, score in pairs:
            if idx < 0 or score < min_score:
                continue
            item = self.metadata[idx].copy()
            item["score"] = round(float(score), 4)
            results.append(item)

        return results


def write_summary(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = []
    for row in rows:
        for rank, cand in enumerate(row.get("candidates", []), start=1):
            flat.append(
                {
                    "incident_id": row.get("incident_id", ""),
                    "rank": rank,
                    "attack_id": cand.get("attack_id", ""),
                    "attack_name": cand.get("attack_name", ""),
                    "score": cand.get("score", ""),
                    "tactics": json.dumps(cand.get("tactics", []), ensure_ascii=False),
                }
            )
    pd.DataFrame(flat).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Récupération RAG ATT&CK")
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    retriever = AttackRagRetriever(args.store_dir)

    if args.query:
        results = retriever.retrieve(args.query, top_k=args.top_k, min_score=args.min_score)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier incidents introuvable : {args.input}\n"
            "Lancez d'abord : python -m e3_pipeline.ingest_vcdb --limit 20"
        )

    incidents = read_jsonl(args.input, limit=args.limit)
    output_rows = []

    for incident in tqdm(incidents, desc="RAG retrieval"):
        query_text = incident_to_query_text(incident)
        candidates = retriever.retrieve(query_text, top_k=args.top_k, min_score=args.min_score)
        output_rows.append(
            {
                "incident_id": incident.get("incident_id", ""),
                "query_text": query_text,
                "candidates": candidates,
            }
        )

    write_jsonl(args.output, output_rows)
    write_summary(args.summary, output_rows)

    print(f"OK : {len(output_rows)} incidents traités")
    print(f"Candidats JSONL : {args.output}")
    print(f"Résumé CSV      : {args.summary}")


if __name__ == "__main__":
    main()
