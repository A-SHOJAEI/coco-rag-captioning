#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR=".venv"
GET_PIP_PATH="${REPO_ROOT}/.cache/get-pip.py"

mkdir -p .cache

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/pip" ]]; then
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$GET_PIP_PATH"
  elif command -v wget >/dev/null 2>&1; then
    wget -q https://bootstrap.pypa.io/get-pip.py -O "$GET_PIP_PATH"
  else
    echo "Error: curl or wget is required to download get-pip.py" >&2
    exit 1
  fi
  "$VENV_DIR/bin/python" "$GET_PIP_PATH"
fi

"$VENV_DIR/bin/pip" install --upgrade pip setuptools wheel
"$VENV_DIR/bin/pip" install -r requirements.txt
"$VENV_DIR/bin/pip" install -e .

echo "Virtual environment ready at $VENV_DIR"
