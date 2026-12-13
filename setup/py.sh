#!/bin/bash
# Runs the project's Python (Ubuntu venv) from the project root.  Usage: setup/py.sh -m src.storebrain.load_data
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec ~/venvs/great-project/bin/python "$@"
