#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u expression_rank.py
"$py" four_stack.py --pairwise two-expressions option-reader fewshot adapt expression
"$py" support.py two-expressions two-expressions-support --reader-evidence adapt
"$py" publish_fixed.py two-expressions-support 2b
