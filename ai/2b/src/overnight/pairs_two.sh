#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
readers=(option-reader fewshot adapt)
for round in trained judge sentence; do
    if [[ "$round" != trained ]]; then
        while [[ ! -s "$round.csv" ]]; do sleep 35; done
        readers+=("$round")
    fi
    "$py" four_stack.py --pairwise "two-pairs-$round" "${readers[@]}"
    "$py" support.py "two-pairs-$round" "two-pairs-$round-support" --reader-evidence adapt
    "$py" publish_fixed.py "two-pairs-$round-support" 2b
done
