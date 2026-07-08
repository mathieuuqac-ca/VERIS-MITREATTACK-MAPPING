\
"""
Semaine 7 — Construction de la base vectorielle ATT&CK.

Objectif E3 :
- parser les techniques ATT&CK depuis le STIX JSON ;
- encoder les descriptions dans un espace vectoriel ;
- construire une base de recherche de similarité ;
- sauvegarder les artefacts pour la récupération RAG.

Backend par défaut : sklearn TF-IDF + cosine similarity.
Backend optionnel : faiss, si faiss-cpu est installé.

Usage :
    python -m e3_pipeline.build_attack_vector_store
    python -m e3_pipeline.build_attack_vector_store --backend faiss
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


DEFAULT_STIX = Path("data/raw/attack/enterprise-attack.json")
DEFAULT_JSONL = Path("data/processed/attack/attack_techniques.jsonl")
DEFAULT_CSV = Path("data/processed/attack/attack_techniques.csv")
DEFAULT_STORE_DIR = Path("outputs/rag/attack_vector_store")


def get_attack_id(obj: Dict[str, Any]) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return ""


def get_attack_url(obj: Dict[str, Any]) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("url"):
            return ref["url"]
    return ""


def get_tactics(obj: Dict[str, Any]) -> List[str]:
    tactics = []
    for phase in obj.get("kill_chain_phases", []):
        if phase.get("kill_chain_name") == "mitre-attack" and phase.get("phase_name"):
            tactics.append(phase["phase_name"])
    return sorted(set(tactics))


def clean_text(text: str) -> str:
    return " ".join(str(text or "").replace("\n", " ").split())


def technique_to_text(row: Dict[str, Any]) -> str:
    parts = [
        f"Technique ID: {row.get('attack_id', '')}",
        f"Name: {row.get('attack_name', '')}",
        f"Tactics: {' '.join(row.get('tactics', []))}",
        f"Platforms: {' '.join(row.get('platforms', []))}",
        f"Data sources: {' '.join(row.get('data_sources', []))}",
        f"Description: {row.get('description', '')}",
        f"Detection: {row.get('detection', '')}",
    ]
    return "\n".join(part for part in parts if part.strip())


def extract_techniques(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue

        attack_id = get_attack_id(obj)
        if not attack_id:
            continue

        row = {
            "attack_id": attack_id,
            "attack_name": obj.get("name", ""),
            "description": clean_text(obj.get("description", "")),
            "detection": clean_text(obj.get("x_mitre_detection", "")),
            "tactics": get_tactics(obj),
            "platforms": obj.get("x_mitre_platforms", []),
            "data_sources": obj.get("x_mitre_data_sources", []),
            "is_subtechnique": bool(obj.get("x_mitre_is_subtechnique", False)),
            "stix_id": obj.get("id", ""),
            "url": get_attack_url(obj),
        }
        row["rag_text"] = technique_to_text(row)
        rows.append(row)

    return sorted(rows, key=lambda r: r["attack_id"])


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for row in rows:
        item = row.copy()
        for key in ["tactics", "platforms", "data_sources"]:
            item[key] = json.dumps(item.get(key, []), ensure_ascii=False)
        flat_rows.append(item)
    pd.DataFrame(flat_rows).to_csv(path, index=False)


def build_sklearn_store(rows: List[Dict[str, Any]], store_dir: Path) -> Dict[str, Any]:
    texts = [row["rag_text"] for row in rows]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=80000,
        stop_words="english",
    )
    matrix = vectorizer.fit_transform(texts)
    matrix = normalize(matrix, norm="l2", axis=1)

    joblib.dump(vectorizer, store_dir / "tfidf_vectorizer.joblib")
    joblib.dump(matrix, store_dir / "tfidf_matrix.joblib")

    return {
        "backend": "sklearn",
        "vectorizer": "tfidf_vectorizer.joblib",
        "matrix": "tfidf_matrix.joblib",
        "num_vectors": matrix.shape[0],
        "num_features": matrix.shape[1],
    }


def build_faiss_store(rows: List[Dict[str, Any]], store_dir: Path) -> Dict[str, Any]:
    try:
        import faiss  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "FAISS n'est pas installé. Installez faiss-cpu ou utilisez --backend sklearn."
        ) from exc

    texts = [row["rag_text"] for row in rows]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=80000,
        stop_words="english",
    )
    sparse_matrix = vectorizer.fit_transform(texts)
    sparse_matrix = normalize(sparse_matrix, norm="l2", axis=1)
    dense_matrix = sparse_matrix.astype(np.float32).toarray()

    index = faiss.IndexFlatIP(dense_matrix.shape[1])
    index.add(dense_matrix)

    faiss.write_index(index, str(store_dir / "faiss.index"))
    joblib.dump(vectorizer, store_dir / "tfidf_vectorizer.joblib")

    return {
        "backend": "faiss",
        "index": "faiss.index",
        "vectorizer": "tfidf_vectorizer.joblib",
        "num_vectors": int(dense_matrix.shape[0]),
        "num_features": int(dense_matrix.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Construire base vectorielle ATT&CK")
    parser.add_argument("--stix", type=Path, default=DEFAULT_STIX)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument("--backend", choices=["sklearn", "faiss"], default="sklearn")
    args = parser.parse_args()

    if not args.stix.exists():
        raise FileNotFoundError(
            f"Fichier STIX introuvable : {args.stix}\n"
            "Lancez d'abord : python -m e3_pipeline.fetch_attack_stix"
        )

    bundle = json.loads(args.stix.read_text(encoding="utf-8"))
    rows = extract_techniques(bundle)

    args.store_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_jsonl, rows)
    write_csv(args.out_csv, rows)

    metadata_path = args.store_dir / "metadata.jsonl"
    write_jsonl(metadata_path, rows)

    if args.backend == "faiss":
        store_info = build_faiss_store(rows, args.store_dir)
    else:
        store_info = build_sklearn_store(rows, args.store_dir)

    manifest = {
        "backend": args.backend,
        "stix_file": str(args.stix),
        "techniques_jsonl": str(args.out_jsonl),
        "techniques_csv": str(args.out_csv),
        "metadata": str(metadata_path),
        **store_info,
    }

    (args.store_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"OK : {len(rows)} techniques ATT&CK extraites")
    print(f"Techniques JSONL : {args.out_jsonl}")
    print(f"Techniques CSV   : {args.out_csv}")
    print(f"Vector store     : {args.store_dir}")
    print(f"Backend          : {args.backend}")


if __name__ == "__main__":
    main()
