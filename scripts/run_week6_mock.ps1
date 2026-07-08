\
# Semaine 6 — validation environnement / checkpoints / monitoring
# À lancer depuis la racine du projet dans PowerShell.

$env:PYTHONPATH = "$PWD\src"

python -m e3_pipeline.gpu_check
python -m e3_pipeline.mock_training_run --steps 60 --checkpoint-every 20
python -m e3_pipeline.training_monitor --run-dir outputs/training_runs/mock_week6_run
python -m e3_pipeline.checkpoint_manager --run-dir outputs/training_runs/mock_week6_run --keep-last 2
