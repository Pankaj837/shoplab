#!/bin/bash
# One command to make the project run on a new laptop. Run inside Ubuntu (WSL), or double-click setup/SETUP.bat.
# Safe to run again: whatever is already there is skipped.
# Downloads about 10 GB the first time (Python packages from pypi.org and download.pytorch.org,
# Ollama from github.com, models from ollama.com and huggingface.co). Needs about 20 GB free.
#   setup/setup-all.sh            everything except CrewAI
#   setup/setup-all.sh --crew     also CrewAI (about 800 MB more)
set -e
cd "$(dirname "$0")/.."
V=~/venvs/great-project
step() { echo; echo "=== $1"; }

step "1/7 Python"
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' ||
  { echo "Needs Python 3.12 (Ubuntu 24.04 has it). Found: $(python3 --version)"; exit 1; }
if [ ! -x "$V/bin/pip" ]; then
  if python3 -c 'import ensurepip' 2>/dev/null; then
    python3 -m venv "$V"
  elif python3 -m pip --version >/dev/null 2>&1; then
    [ -x "$V/bin/python" ] || python3 -m venv --without-pip "$V"
    python3 -m pip --python "$V/bin/python" install -q pip
  else
    echo "Ubuntu is missing one package. Run this once (it asks for your Ubuntu password), then run setup again:"
    echo "  sudo apt update && sudo apt install -y python3-venv"
    exit 1
  fi
fi

step "2/7 Packages (exact versions)"
"$V/bin/pip" install -q -r setup/requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130

step "3/7 Local chat model"
bash setup/install-ollama.sh > /dev/null
setup/start-ollama.sh
OLLAMA_MODELS=~/ollama/models ~/ollama/bin/ollama list | grep -q "qwen3:4b-instruct-2507-q4_K_M" ||
  OLLAMA_MODELS=~/ollama/models ~/ollama/bin/ollama pull qwen3:4b-instruct-2507-q4_K_M

step "4/7 Small models from Hugging Face"
PYTHONPATH=. "$V/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
from src.common.hub import revision
for name in ["sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2",
             "Qwen/Qwen2.5-0.5B-Instruct"]:
    snapshot_download(name, revision=revision(name), ignore_patterns=["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot"])
    print("ok", name)
PY

step "5/7 Data and trained models"
if [ ! -f data/processed/store.db ]; then
  if [ ! -f data/raw/online_retail_II.xlsx ]; then
    echo "data/raw/online_retail_II.xlsx is missing (it is not stored in git)."
    echo "Download 'Online Retail II' from https://archive.ics.uci.edu/dataset/502 into data/raw/, then run this again."
    exit 1
  fi
  setup/py.sh -m src.storebrain.load_data
fi
# each check looks for the LAST model a script writes, so a run that stopped half way is done again
[ -f models/recommender.joblib ] || setup/run_storebrain.sh
[ -f models/seq2seq_attention.pt ] || setup/run_reviewlens_text.sh
[ -d models/qwen_headline_lora ] || setup/run_reviewlens_deep.sh
[ -f 2-reviewlens/RESULTS.md ] && setup/py.sh -m src.reviewlens.make_results > /dev/null
# ShipIt reports (drift, fairness, 95% ranges, model cards): quick, no chat model needed
for m in drift fairness uncertainty model_cards; do setup/py.sh -m src.shipit.$m > /dev/null; done

step "6/7 CrewAI (optional)"
if [ "$1" = "--crew" ] && [ ! -x ~/venvs/great-project-crew/bin/python ]; then
  python3 -m venv --without-pip ~/venvs/great-project-crew
  "$V/bin/pip" --python ~/venvs/great-project-crew/bin/python install -q crewai==1.15.51
else
  echo "skipped (use --crew)"
fi

step "7/7 Tests"
setup/py.sh -m pytest -q
echo
echo "SETUP-DONE. See 'Run it' in README.md for the commands."
