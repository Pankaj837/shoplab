#!/bin/bash
# Extra free checks: bandit (security), codespell (spelling), shellcheck (shell scripts).
# They live in their own venv so the project's pinned libraries stay untouched:
#   python3 -m venv --without-pip ~/venvs/checkers
#   uv pip install --python ~/venvs/checkers/bin/python bandit==1.9.4 codespell==2.4.3 shellcheck-py==0.11.0.1
set -e
cd "$(dirname "$0")/.."
C=~/venvs/checkers/bin
files() { git ls-files --cached --others --exclude-standard "$@"; }   # tracked + new, never ignored files
mapfile -t PY < <(files "*.py" | grep -v "^tests/")
mapfile -t TESTS < <(files "tests/*.py")
mapfile -t SH < <(files "*.sh")
mapfile -t TEXT < <(files | grep -vE "\.(png|pdf|json)$|lock\.txt$")

echo "== bandit (code)";  "$C/bandit" -q -c pyproject.toml "${PY[@]}"
# tests use assert (that is how pytest works), a dummy AWS secret and random test inputs on purpose
echo "== bandit (tests)"; "$C/bandit" -q -c pyproject.toml -s B101,B106,B311 "${TESTS[@]}"
echo "== codespell";      "$C/codespell" "${TEXT[@]}"
echo "== shellcheck";     "$C/shellcheck" -e SC2012 "${SH[@]}"   # SC2012: 'ls' only prints a folder for the user to read
echo "ALL CHECKERS CLEAN"
