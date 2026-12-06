#!/bin/bash
set -eu
while systemctl --user is-active --quiet nto-2b-closed; do sleep 8; done
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u passage_index.py >passage-index.log 2>&1
"$py" -u passage_rank.py >passage-rank.log 2>&1
"$py" -u support.py grounded passage-support --reader-evidence passage >>passage-rank.log 2>&1
