#!/usr/bin/env sh
# Makes a Python environment inside the program folder and installs what training needs (about 3 to 4 GB).
cd "$(dirname "$0")" || exit 1
set -e
[ -x env/bin/python ] || python3 -m venv env
env/bin/python -m pip install --upgrade pip
env/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
env/bin/python -m pip install -r requirements-train.txt
[ -f corpus/ordinary.jsonl ] || env/bin/python corpus/make_ordinary.py
[ -f settings.local.json ] || echo '{"python": {"train": "env/bin/python", "qwen4": "env/bin/python"}}' > settings.local.json
echo "Done. Start the program with ./start.sh"
