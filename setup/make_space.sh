#!/bin/bash
# Assembles a folder you can push to a Hugging Face Space (Docker type) to publish the StoreBrain dashboard.
# It only copies files. Creating the Space and pushing it are your steps (see 4-shipit/DEPLOY.md).
cd "$(dirname "$0")/.." || exit 1
out=data/processed/hf-space
rm -rf "$out"; mkdir -p "$out/data/processed" "$out/models" "$out/1-storebrain"
cp -r src "$out/"; find "$out/src" -name __pycache__ -type d -exec rm -rf {} +
cp -r 1-storebrain/reports "$out/1-storebrain/"
cp models/*.joblib "$out/models/"
cp data/processed/store.db "$out/data/processed/"
cp infra/hf-space/Dockerfile infra/hf-space/README.md infra/hf-space/requirements.txt "$out/"
printf '*.db filter=lfs diff=lfs merge=lfs -text\n*.joblib filter=lfs diff=lfs merge=lfs -text\n' > "$out/.gitattributes"
du -sh "$out"
