\
# Initialisation Git LFS pour Windows PowerShell.
# Lancer depuis la racine du projet.

git lfs install
git lfs track "data/raw/**"
git lfs track "data/processed/**"
git lfs track "*.jsonl"
git lfs track "*.csv"
git lfs track "*.xlsx"

git add .gitattributes
git status
