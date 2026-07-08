
# Évaluer les prédictions zéro-shot après remplissage du template ground truth.
$env:PYTHONPATH = "$PWD\src"
python -m e3_pipeline.build_ground_truth --incident-template data/processed/ground_truth_attack_mapping_template.csv
python -m e3_pipeline.evaluate_predictions --predictions outputs/predictions_zero_shot.jsonl --ground-truth data/processed/ground_truth_attack_mapping.jsonl --experiment-name zero_shot_mock
python -m e3_pipeline.compare_experiments
