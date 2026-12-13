#!/bin/bash
# ReviewLens steps 2.1-2.4 (text). Each step logs to data/processed/<step>.log.
cd "$(dirname "$0")/.." || exit 1
failed=0
for step in text_baselines rnn_models autocomplete seq2seq; do
  echo "=== $step $(date +%T)"
  setup/py.sh -m src.reviewlens.$step > data/processed/rl_$step.log 2>&1 || { echo "FAILED $step (see data/processed/rl_$step.log)"; failed=1; }
done
echo REVIEWLENS-TEXT-DONE
exit $failed
