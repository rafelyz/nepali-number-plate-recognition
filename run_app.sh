#!/bin/sh
# One step: make a private Python environment (first time only), install the packages, start the web page.
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating a private environment in .venv and installing packages (a few minutes) ..."
  "$PY" -m venv .venv || { echo "Could not create the environment. Is Python 3 installed?"; exit 1; }
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt || { echo "Package install failed: see the message above."; exit 1; }
fi
( sleep 6; command -v open >/dev/null && open "http://127.0.0.1:8000" || command -v xdg-open >/dev/null && xdg-open "http://127.0.0.1:8000" ) >/dev/null 2>&1 &
exec .venv/bin/python app.py
