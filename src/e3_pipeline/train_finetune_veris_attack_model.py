"""
Entraînement FINE_TUNE local sur les mappings VERIS -> MITRE ATT&CK officiels.

Objectif :
- utiliser official_veris_attack_mapping.jsonl comme dataset expert ;
- entraîner un modèle multi-label VERIS -> ATT&CK ;
- sauvegarder le modèle ;
- produire une vraie solution FINE_TUNE, pas seulement un modèle Hugging Face testé.

Commande :
    python -m e3_pipeline.train_finetune_veris_attack_model
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer


DEFAULT_INPUT = Path("data/processed/official_veris_attack_mapping.jsonl")
DEFAULT_MODEL_DIR = Path("models/finetune_veris_attack")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def mapping_to_text(row: Dict[str, Any]) -> str:
    return (
        f"capability_group: {row.get('capability_group', '')}\n"
        f"veris_id: {row.get('veris_id', '')}\n"
        f"veris_value: {row.get('veris_value', '')}"
    )


def main() -> None:
    if not DEFAULT_INPUT.exists():
        raise FileNotFoundError(
            f"Dataset officiel introuvable : {DEFAULT_INPUT}\n"
            "Lance d'abord : python -m e3_pipeline.build_official_veris_attack_dataset"
        )

    rows = read_jsonl(DEFAULT_INPUT)
    rows = [row for row in rows if row.get("attack_ids")]

    if not rows:
        raise RuntimeError("Aucun mapping exploitable trouvé.")

    x_texts = [mapping_to_text(row) for row in rows]
    y_labels = [row["attack_ids"] for row in rows]

    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(y_labels)

    clf = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                    )
                ),
            ),
        ]
    )

    clf.fit(x_texts, y)

    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(clf, DEFAULT_MODEL_DIR / "model.joblib")
    joblib.dump(mlb, DEFAULT_MODEL_DIR / "label_binarizer.joblib")

    metadata = {
        "model_type": "TF-IDF + OneVsRest LogisticRegression",
        "training_source": str(DEFAULT_INPUT),
        "num_training_examples": len(rows),
        "num_attack_labels": len(mlb.classes_),
        "labels": list(mlb.classes_),
    }

    with (DEFAULT_MODEL_DIR / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print("OK : modèle FINE_TUNE entraîné")
    print(f"Exemples entraînement : {len(rows)}")
    print(f"Labels ATT&CK : {len(mlb.classes_)}")
    print(f"Dossier modèle : {DEFAULT_MODEL_DIR}")


if __name__ == "__main__":
    main()