
# Créer les templates à remplir pour la vérité terrain expert.
$env:PYTHONPATH = "$PWD\src"
python -m e3_pipeline.create_ground_truth_template --limit 20
python -m e3_pipeline.create_reference_mapping_template --limit 20
