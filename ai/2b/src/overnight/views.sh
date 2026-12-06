#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
"$py" -u archive_views.py --socket "$PWD/gguf/reader.sock"
"$py" -u rank_views.py
"$py" publish_fixed.py archive-reader 4b
