
# Évaluer la variante RAG si outputs/rag/rag_predictions_mock.jsonl existe.
$env:PYTHONPATH = "$PWD\src"
python -m e3_pipeline.evaluate_predictions --predictions outputs/rag/rag_predictions_mock.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name rag_mock
python -m e3_pipeline.compare_experiments
