\
#!/usr/bin/env bash
set -e

export PYTHONPATH="$PWD/src"

python -m e3_pipeline.example_retriever --top-k 3 --limit 20
python -m e3_pipeline.build_few_shot_requests --limit 5
