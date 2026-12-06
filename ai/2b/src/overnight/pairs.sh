#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
for mode in facts reason; do
    while [[ ! -s reader4-"$mode".csv ]]; do sleep 25; done
    readers=(reader4-facts reader4-facts-calc)
    if [[ "$mode" == reason ]]; then readers+=(reader4-reason); fi
    "$py" four_stack.py --pairwise "paired-$mode" "${readers[@]}"
    "$py" support.py "paired-$mode" "paired-$mode-support" --reader-evidence "reader4-$mode"
    "$py" publish_fixed.py "paired-$mode-support" 4b
done
