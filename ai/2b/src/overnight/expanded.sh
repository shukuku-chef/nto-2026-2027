#!/bin/bash
set -eu
sock="$PWD/gguf/reader.sock"
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u reader4.py --socket "$sock" --mode strict >gguf/strict.log 2>&1
"$py" -u strict_score.py >>gguf/strict.log
"$py" publish_fixed.py strict-end-to-end 4b >>gguf/strict.log
bash letters.sh >letters.log 2>&1
bash views.sh >views.log 2>&1
"$py" -u query_plan.py --socket "$sock" >gguf/queries.log 2>&1
"$py" -u clauses.py --plans query-plan.jsonl >expanded.log 2>&1
"$py" -u support.py grounded expanded-support --reader-evidence expanded >>expanded.log 2>&1
"$py" -u reader4.py --socket "$sock" --mode expanded >gguf/expanded.log 2>&1
"$py" data/submission.py reader4-expanded.csv --questions data/test.csv --corpus data/corpus.parquet >>gguf/expanded.log
"$py" -u reader4.py --socket "$sock" --mode decision >gguf/decision.log 2>&1
"$py" data/submission.py reader4-decision.csv --questions data/test.csv --corpus data/corpus.parquet >>gguf/decision.log
