# Mapping automatique VERIS → MITRE ATT&CK avec IA

## Présentation du projet

Ce projet a pour objectif de reproduire automatiquement un mapping entre le vocabulaire **VERIS** et le framework **MITRE ATT&CK** à l’aide de techniques d’intelligence artificielle.

Le pipeline développé permet de partir de données structurées en VERIS, de générer automatiquement des correspondances vers des techniques MITRE ATT&CK, puis d’évaluer la qualité des prédictions par rapport à une référence experte.

Le projet combine trois approches :

| Approche | Description | Dossier final |
|---|---|---|
| `PROMPT` | LLM zéro-shot appelé via API Together | `Solution/Solution_PROMPT` |
| `RAG` | LLM enrichi par récupération de contexte MITRE ATT&CK | `Solution/Solution_RAG` |
| `FINE_TUNE` | Modèle local entraîné sur des mappings VERIS → ATT&CK officiels | `Solution/Solution_FINE_TUNE` |

Chaque approche produit les **7 fichiers JSON attendus** au format `veris_to_mitre`.

---

## Objectifs

Le projet répond aux objectifs suivants :

- lire et normaliser des incidents VCDB structurés selon VERIS ;
- extraire les champs VERIS utiles : acteur, action, actif, attribut ;
- appeler un LLM zéro-shot via API ;
- construire une approche RAG basée sur MITRE ATT&CK ;
- entraîner un modèle local de type fine-tune supervisé léger ;
- intégrer un modèle Hugging Face déjà fine-tuned ;
- comparer les prédictions avec une vérité terrain experte ;
- calculer automatiquement les métriques TP, FP, FN, précision, rappel et F1 ;
- exporter les résultats dans le format final attendu par le projet.

---
## Prérequis

Avant de lancer le projet, il faut disposer de :

- Python 3.10 ou supérieur ;
- Git ;
- Visual Studio Code ;
- un terminal PowerShell sous Windows ;
- une clé API Together AI pour les appels LLM ;
- une connexion Internet pour télécharger VCDB, MITRE ATT&CK et les mappings CTID ;
- les dépendances Python listées dans `requirements.txt`.

Le projet a été développé et testé sous Windows avec Visual Studio Code.
---

## Pipeline général

```text
VCDB / VERIS
→ ingestion des incidents
→ normalisation CSV / JSONL
→ prédictions IA
   ├── PROMPT : LLM zéro-shot via API Together
   ├── RAG : récupération de techniques MITRE ATT&CK + LLM
   └── FINE_TUNE : modèle local entraîné sur mapping officiel
→ comparaison avec vérité terrain
→ calcul TP / FP / FN / précision / rappel / F1
→ export final des fichiers JSON veris_to_mitre
```

---

## Structure du projet

```text
E3_VERIS_ATTACK_VSCode_S2_S4/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── configs/
├── prompts/
├── data/
│   ├── processed/
│   │   ├── incidents_clean.csv
│   │   ├── incidents_clean.jsonl
│   │   ├── ground_truth_attack_mapping.jsonl
│   │   ├── official_veris_attack_mapping.csv
│   │   └── official_veris_attack_mapping.jsonl
│   └── raw/
│       ├── VCDB/
│       ├── attack/
│       └── attack_to_veris/
├── src/
│   └── e3_pipeline/
│       ├── ingest_vcdb.py
│       ├── llm_wrapper.py
│       ├── fetch_attack_stix.py
│       ├── build_attack_vector_store.py
│       ├── attack_rag_retriever.py
│       ├── rag_inference_wrapper.py
│       ├── build_official_veris_attack_dataset.py
│       ├── train_finetune_veris_attack_model.py
│       ├── predict_finetune_solution.py
│       ├── evaluate_predictions.py
│       ├── compare_experiments.py
│       └── export_prof_exact_format.py
├── outputs/
│   └── evaluation/
│       └── experiments_comparison.csv
├── Solution/
│   ├── Solution_PROMPT/
│   ├── Solution_RAG/
│   └── Solution_FINE_TUNE/
├── Resultat/
│   ├── Resultat_PROMPT/
│   ├── Resultat_RAG/
│   └── Resultat_FINE_TUNE/
├── docs/
└── tests/
```

---

## Données utilisées

### VCDB / VERIS

Les incidents proviennent de la base VCDB, structurée selon le schéma VERIS.

Les champs principaux extraits sont :

- `incident_id`
- `incident_text`
- `veris_actor`
- `veris_action`
- `veris_asset`
- `veris_attribute`

Les fichiers générés sont :

```text
data/processed/incidents_clean.csv
data/processed/incidents_clean.jsonl
```

### MITRE ATT&CK

Le référentiel MITRE ATT&CK Enterprise est utilisé pour récupérer les techniques, leurs descriptions et leurs tactiques.

Les fichiers générés sont :

```text
data/processed/attack/attack_techniques.csv
data/processed/attack/attack_techniques.jsonl
outputs/rag/attack_vector_store/
```

### Mapping officiel VERIS → ATT&CK

Le projet utilise également le mapping officiel CTID / MITRE Engenuity afin de construire une référence expert et d’entraîner la solution `FINE_TUNE`.

Les fichiers générés sont :

```text
data/processed/official_veris_attack_mapping.csv
data/processed/official_veris_attack_mapping.jsonl
```

---

## Installation

### 1. Créer l’environnement virtuel

```powershell
python -m venv .venv
```

Activer l’environnement sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Si PowerShell bloque l’activation :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Installer les dépendances

```powershell
python -m pip install -r requirements.txt
```

### 3. Définir le chemin Python

```powershell
$env:PYTHONPATH = "$PWD\src"
```

### 4. Configurer les variables d’environnement

Créer un fichier `.env` à partir de `.env.example`.

Exemple :

```env
TOGETHER_API_KEY=your_together_api_key_here
TOGETHER_BASE_URL=https://api.together.ai/v1
TOGETHER_MODEL=meta-llama/Llama-3.3-70B-Instruct-Turbo

LLM_REQUEST_DELAY_SECONDS=1.0
LLM_MAX_RETRIES=3
```

Le fichier `.env` ne doit jamais être versionné sur GitHub.

---

## Exécution complète du pipeline

### 1. Télécharger VCDB

```powershell
git clone https://github.com/vz-risk/VCDB data/raw/VCDB
```

### 2. Ingestion et normalisation des incidents

Test sur 20 incidents :

```powershell
python -m e3_pipeline.ingest_vcdb --limit 20
```

Traitement complet :

```powershell
python -m e3_pipeline.ingest_vcdb
```

Sorties :

```text
data/processed/incidents_clean.csv
data/processed/incidents_clean.jsonl
logs/ingest_vcdb.log
```

---

## Vérité terrain

Un fichier de vérité terrain est utilisé pour comparer les techniques prédites par les modèles avec les techniques attendues.

Fichier source :

```text
data/processed/ground_truth_attack_mapping_template.csv
```

Fichier exploitable :

```text
data/processed/ground_truth_attack_mapping.jsonl
```

Commande :

```powershell
python -m e3_pipeline.build_ground_truth --incident-template data/processed/ground_truth_attack_mapping_template.csv
```

---

## Approche 1 — PROMPT : LLM zéro-shot via API Together

Le fichier principal est :

```text
src/e3_pipeline/llm_wrapper.py
```

Cette approche envoie directement un incident VERIS au LLM et lui demande de produire une liste de techniques MITRE ATT&CK.

Mode mock :

```powershell
python -m e3_pipeline.llm_wrapper --mock --limit 5
```

Mode API réel :

```powershell
python -m e3_pipeline.llm_wrapper --limit 20 --output outputs/predictions_zero_shot_api_20.jsonl
```

Sortie :

```text
outputs/predictions_zero_shot_api_20.jsonl
```

Évaluation :

```powershell
python -m e3_pipeline.evaluate_predictions --predictions outputs/predictions_zero_shot_api_20.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name zero_shot_together_api_20
```

---

## Approche 2 — RAG : récupération de contexte MITRE ATT&CK

Les fichiers principaux sont :

```text
src/e3_pipeline/fetch_attack_stix.py
src/e3_pipeline/build_attack_vector_store.py
src/e3_pipeline/attack_rag_retriever.py
src/e3_pipeline/rag_inference_wrapper.py
```

Le RAG récupère d’abord les techniques MITRE ATT&CK les plus proches de l’incident, puis les injecte dans le prompt envoyé au LLM.

Télécharger ATT&CK :

```powershell
python -m e3_pipeline.fetch_attack_stix
```

Construire la base vectorielle :

```powershell
python -m e3_pipeline.build_attack_vector_store --backend sklearn
```

Lancer l’inférence RAG :

```powershell
python -m e3_pipeline.rag_inference_wrapper --top-k 5 --limit 20 --output outputs/rag/rag_predictions_api_20.jsonl
```

Évaluation :

```powershell
python -m e3_pipeline.evaluate_predictions --predictions outputs/rag/rag_predictions_api_20.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name rag_together_api_20
```

---

## Approche 3 — FINE_TUNE : modèle local entraîné

Les fichiers principaux sont :

```text
src/e3_pipeline/build_official_veris_attack_dataset.py
src/e3_pipeline/train_finetune_veris_attack_model.py
src/e3_pipeline/predict_finetune_solution.py
```

Cette approche extrait les mappings officiels VERIS → MITRE ATT&CK, puis entraîne un modèle local de classification multi-label.

### 1. Télécharger les mappings officiels

```powershell
git clone https://github.com/center-for-threat-informed-defense/attack_to_veris data/raw/attack_to_veris
```

### 2. Extraire le dataset officiel

```powershell
python -m e3_pipeline.build_official_veris_attack_dataset
```

Sorties :

```text
data/processed/official_veris_attack_mapping.csv
data/processed/official_veris_attack_mapping.jsonl
```

### 3. Entraîner le modèle local

```powershell
python -m e3_pipeline.train_finetune_veris_attack_model
```

Sorties :

```text
models/finetune_veris_attack/model.joblib
models/finetune_veris_attack/label_binarizer.joblib
models/finetune_veris_attack/metadata.json
```

### 4. Générer les prédictions

```powershell
python -m e3_pipeline.predict_finetune_solution --limit 20 --threshold 0.50 --top-k 5
```

Sortie :

```text
outputs/finetune_trained_predictions.jsonl
```

Évaluation :

```powershell
python -m e3_pipeline.evaluate_predictions --predictions outputs/finetune_trained_predictions.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name fine_tune_trained_official_20
```

---

## Modèle Hugging Face déjà fine-tuned

En plus du modèle local, un modèle Hugging Face déjà fine-tuned a été testé :

```text
Sana9/securebert-vuln2attack-flat
```

Fichier :

```text
src/e3_pipeline/hf_model_prediction_template.py
```

Commande :

```powershell
python -m e3_pipeline.hf_model_prediction_template --limit 20
```

Cette expérience a montré que le modèle fonctionne techniquement, mais qu’il n’est pas directement adapté aux incidents VCDB/VERIS. Il produit beaucoup de faux positifs avec les paramètres initiaux.

---

## Évaluation

Le fichier principal d’évaluation est :

```text
src/e3_pipeline/evaluate_predictions.py
```

Il compare :

```text
techniques prédites par le modèle
vs
techniques attendues dans la vérité terrain
```

Les métriques calculées sont :

| Métrique | Signification |
|---|---|
| TP | Vrai positif : technique correctement prédite |
| FP | Faux positif : technique prédite en trop |
| FN | Faux négatif : technique attendue mais manquée |
| Précision | Part des prédictions qui sont correctes |
| Rappel | Part des techniques attendues retrouvées |
| F1 | Moyenne harmonique entre précision et rappel |

Comparer toutes les expériences :

```powershell
python -m e3_pipeline.compare_experiments
```

Sortie principale :

```text
outputs/evaluation/experiments_comparison.csv
```

---

## Résultats expérimentaux principaux

Les résultats détaillés sont disponibles dans :

```text
outputs/evaluation/experiments_comparison.csv
```

Résultats principaux obtenus sur l’échantillon de 19 incidents uniques :

| Expérience | TP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `zero_shot_together_api_20` | 6 | 18 | 1 | 0.2500 | 0.8571 | 0.3871 |
| `rag_together_api_20` | 2 | 12 | 5 | 0.1429 | 0.2857 | 0.1905 |
| `fine_tune_trained_official_20` | 1 | 778 | 6 | 0.0013 | 0.1429 | 0.0025 |
| `hf_finetuned_model_20` | 0 | 95 | 7 | 0.0000 | 0.0000 | 0.0000 |
| `hf_finetuned_t08_k1_20` | 0 | 1 | 7 | 0.0000 | 0.0000 | 0.0000 |

Le meilleur résultat réel obtenu sur les incidents VCDB est le modèle zéro-shot via API Together, avec un F1-score de 0.3871.

Il obtient un rappel élevé de 0.8571, ce qui signifie qu’il retrouve la majorité des techniques attendues. En revanche, sa précision reste limitée à 0.2500, car il prédit aussi plusieurs techniques en trop.

La solution `fine_tune_trained_official_20` couvre beaucoup plus largement les capacités VERIS dans les fichiers JSON finaux, mais son évaluation sur l’échantillon d’incidents donne un score faible : 1 vrai positif, 778 faux positifs et 6 faux négatifs. Cela montre que le modèle entraîné localement généralise mal sur les incidents VCDB, même s’il est utile pour produire une couverture complète du format final `veris_to_mitre`.

---

## Export final au format demandé

Le fichier principal d’export est :

```text
src/e3_pipeline/export_prof_exact_format.py
```

Commande :

```powershell
python -m e3_pipeline.export_prof_exact_format
```

Cette commande génère les dossiers :

```text
Solution/
Resultat/
```

Chaque approche possède les 7 fichiers JSON attendus :

```text
action.hacking.json
action.malware.json
attribute.integrity.json
attribute.confidentiality.json
attribute.availability.json
action.social.json
value_chain.development.json
manifest.json
```

Structure finale :

```text
Solution/
├── Solution_PROMPT/
│   ├── action.hacking.json
│   ├── action.malware.json
│   ├── attribute.integrity.json
│   ├── attribute.confidentiality.json
│   ├── attribute.availability.json
│   ├── action.social.json
│   ├── value_chain.development.json
│   └── manifest.json
├── Solution_RAG/
│   ├── action.hacking.json
│   ├── action.malware.json
│   ├── attribute.integrity.json
│   ├── attribute.confidentiality.json
│   ├── attribute.availability.json
│   ├── action.social.json
│   ├── value_chain.development.json
│   └── manifest.json
└── Solution_FINE_TUNE/
    ├── action.hacking.json
    ├── action.malware.json
    ├── attribute.integrity.json
    ├── attribute.confidentiality.json
    ├── attribute.availability.json
    ├── action.social.json
    ├── value_chain.development.json
    └── manifest.json
```

Le terminal confirme :

```text
Tous les fichiers existent : True
Schéma valide : True
```

---

## Format JSON final

Chaque fichier JSON contient :

```json
{
  "metadata": {
    "veris_version": "1.4.1",
    "mitre_attack_version": "19.1",
    "scope": "action.hacking",
    "method": "PROMPT"
  },
  "veris_to_mitre": [
    {
      "veris_id": "example.veris.id",
      "veris_category": "Hacking",
      "veris_label": "example label",
      "no_mapping_found": false,
      "mitre_mappings": [
        {
          "technique_id": "T1190",
          "technique_name": "Exploit Public-Facing Application",
          "sub_technique_id": null,
          "sub_technique_name": null,
          "tactic(s)": ["initial-access"],
          "mapping_type": "related_to",
          "confidence": "high",
          "confidence_score": 0.85,
          "justification": "Mapping généré automatiquement par le pipeline IA."
        }
      ],
      "ambiguous": false,
      "notes": ""
    }
  ]
}
```

---

## Documentation

Le dossier `docs/` contient plusieurs documents de suivi :

```text
docs/explication_prof.md
docs/kanban_e3_semaines_2_4.md
docs/kanban_final_e3.md
docs/pipeline_final_prof.md
docs/semaine5_E3_compte_rendu.md
docs/semaine6_E3_compte_rendu.md
docs/semaine7_E3_compte_rendu.md
```

Ces documents décrivent :

- le rôle E3 ;
- les étapes de développement ;
- les choix techniques ;
- le pipeline final ;
- les résultats expérimentaux ;
- la reproductibilité.

---

## Sécurité

Le fichier `.env` est ignoré par Git et ne doit jamais être publié.

Ne pas versionner :

```text
.env
.venv/
.ven/
data/raw/
logs/
```

Les clés API Together ou OpenAI ne doivent jamais apparaître dans le dépôt GitHub.

---
## Glossaire

| Terme | Définition |
|---|---|
| VERIS | Framework utilisé pour structurer et décrire des incidents de cybersécurité. |
| VCDB | Base publique d’incidents cybersécurité structurés selon VERIS. |
| MITRE ATT&CK | Référentiel de techniques et tactiques utilisées par des attaquants. |
| Mapping VERIS → ATT&CK | Association entre une capacité ou un champ VERIS et une ou plusieurs techniques MITRE ATT&CK. |
| LLM | Large Language Model, modèle de langage utilisé pour générer des prédictions. |
| Zéro-shot | Méthode où le modèle prédit sans entraînement spécifique sur la tâche. |
| Prompt | Instruction envoyée au modèle pour lui demander une réponse structurée. |
| RAG | Retrieval-Augmented Generation : méthode qui récupère du contexte avant d’interroger le modèle. |
| Fine-tune | Entraînement ou adaptation d’un modèle sur un jeu de données spécifique. |
| JSONL | Format où chaque ligne est un objet JSON indépendant. |
| Vérité terrain | Référence experte utilisée pour évaluer les prédictions du modèle. |
| TP / Vrai positif | Technique correctement prédite par le modèle. |
| FP / Faux positif | Technique prédite en trop par le modèle. |
| FN / Faux négatif | Technique attendue mais oubliée par le modèle. |
| Précision | Proportion des prédictions du modèle qui sont correctes. |
| Rappel | Proportion des techniques attendues qui ont été retrouvées. |
| F1-score | Score qui combine précision et rappel. |
| CTID | Center for Threat-Informed Defense, source utilisée pour les mappings officiels. |
| Together AI | Plateforme API utilisée pour appeler un LLM dans le projet. |

---
## Conclusion

Le projet fournit un pipeline complet de mapping automatique VERIS → MITRE ATT&CK.

Les trois approches demandées sont implémentées :

- `PROMPT` : LLM zéro-shot via API Together ;
- `RAG` : LLM enrichi par récupération de contexte MITRE ATT&CK ;
- `FINE_TUNE` : modèle local entraîné sur mappings officiels.

Le pipeline produit également les livrables finaux au format attendu, avec 7 fichiers JSON par approche et une évaluation automatisée des performances.

Le meilleur résultat expérimental réel sur les incidents VCDB est obtenu par l’approche zéro-shot via API Together, avec un F1-score de 0.3871. La solution FINE_TUNE locale permet toutefois de produire une couverture plus complète des fichiers finaux `veris_to_mitre`, même si ses performances d’évaluation sur l’échantillon d’incidents restent faibles.