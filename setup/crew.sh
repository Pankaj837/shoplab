#!/bin/bash
# CrewAI lives in its own environment. First time:
#   python3 -m venv --without-pip ~/venvs/great-project-crew
#   python3 -m pip --python ~/venvs/great-project-crew/bin/python install crewai     (about 800 MB)
cd "$(dirname "$0")/.." || exit 1
setup/start-ollama.sh || exit 1
PYTHONPATH=. ~/venvs/great-project-crew/bin/python -m src.shoppilot.crew "$@"
