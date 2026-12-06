#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
readers=()
for mode in facts reason expanded decision; do
    while [[ ! -s reader4-"$mode".csv ]]; do sleep 25; done
    readers+=("reader4-$mode")
    if [[ "$mode" == facts ]]; then readers+=("reader4-facts-calc"); fi
    "$py" four_stack.py "four-stack-$mode" "${readers[@]}" >"four-stack-$mode.log" 2>&1
    "$py" support.py "four-stack-$mode" "four-proof-$mode" --reader-evidence "reader4-$mode" >>"four-stack-$mode.log" 2>&1
    "$py" publish_fixed.py "four-proof-$mode" 4b >>"four-stack-$mode.log" 2>&1
done
