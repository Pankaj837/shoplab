#!/bin/bash
# Starts the local Ollama server (no sudo). Models are stored in ~/ollama/models.
export OLLAMA_MODELS=~/ollama/models
export OLLAMA_HOST=127.0.0.1:11434
if curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then echo "already running"; exit 0; fi
nohup ~/ollama/bin/ollama serve > ~/ollama/server.log 2>&1 &
for _ in $(seq 1 30); do curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && echo started && exit 0; sleep 1; done
echo "failed to start"; tail -5 ~/ollama/server.log; exit 1
