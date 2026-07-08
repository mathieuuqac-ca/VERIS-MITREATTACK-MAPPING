\
# Semaine 7 — Base vectorielle ATT&CK + RAG
# À lancer depuis la racine du projet dans PowerShell.

$env:PYTHONPATH = "$PWD\src"

python -m e3_pipeline.fetch_attack_stix
python -m e3_pipeline.build_attack_vector_store --backend sklearn
python -m e3_pipeline.attack_rag_retriever --input data/processed/incidents_clean.jsonl --top-k 5 --limit 5
python -m e3_pipeline.rag_inference_wrapper --mock --top-k 5 --limit 5
