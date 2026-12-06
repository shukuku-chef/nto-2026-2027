#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
for size in tiny base; do
    while [[ ! -s qa-models/"$size"/manifest.json ]]; do sleep 8; done
    "$py" -u qa_spans.py "$size" >"qa-$size.log" 2>&1
    "$py" -u qa_rank.py "$size" >>"qa-$size.log" 2>&1
done
