#!/bin/bash
set -eu
while systemctl --user is-active --quiet nto-2b-options-night; do sleep 15; done
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u choose_rank.py --retrieval-dir . --scores hybrid-choices.jsonl > option-rank.log 2>&1
"$py" data/submission.py option-reader.csv --questions data/test.csv --corpus data/corpus.parquet >>option-rank.log
exec "$py" -u fewshot.py >fewshot.log 2>&1
