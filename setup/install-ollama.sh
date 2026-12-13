#!/bin/bash
# Installs Ollama (official release from github.com/ollama/ollama) into ~/ollama without sudo.
# The version is fixed to the one the results were measured with.
set -e
mkdir -p ~/ollama && cd ~/ollama
if [ ! -x bin/ollama ]; then
  curl -L --fail -o ollama.tar.zst https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-linux-amd64.tar.zst
  ~/venvs/great-project/bin/python - <<'PY'
import tarfile, zstandard, os
with open("ollama.tar.zst", "rb") as f:
    with zstandard.ZstdDecompressor().stream_reader(f) as r:
        with tarfile.open(fileobj=r, mode="r|") as t:
            t.extractall(".")
PY
  rm -f ollama.tar.zst
fi
ls -la bin | head
~/ollama/bin/ollama --version
