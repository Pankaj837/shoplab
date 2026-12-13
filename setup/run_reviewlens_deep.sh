#!/bin/bash
# ReviewLens steps 2.5-2.6 (GPU): image classifier, DistilBERT fine-tune, LoRA headline writer.
cd "$(dirname "$0")/.." || exit 1
failed=0
run() { echo "=== $1 $(date +%T)"; shift; "$@" > "data/processed/rl_$name.log" 2>&1 || { echo "FAILED $name (see data/processed/rl_$name.log)"; failed=1; }; }
name=vision;     run vision     setup/py.sh -m src.reviewlens.vision
name=sentiment;  run sentiment  setup/py.sh -m src.reviewlens.transformer_ft sentiment
name=headlines;  run headlines  setup/py.sh -m src.reviewlens.transformer_ft headlines
name=explain;    REVIEWLENS_DEVICE=cuda run explain setup/py.sh -m src.reviewlens.explain
echo REVIEWLENS-DEEP-DONE
exit $failed
