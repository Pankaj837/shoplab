#!/bin/bash
# Rebuilds every StoreBrain result from the database. Takes about 20-30 minutes.
cd "$(dirname "$0")/.." || exit 1
set -e
for step in eda regression classification clv_probabilistic forecast segments basket fair_checks bandit abtest make_results bundle; do
  echo "=== $step $(date +%T)"
  setup/py.sh -m src.storebrain.$step
done
echo STOREBRAIN-DONE
