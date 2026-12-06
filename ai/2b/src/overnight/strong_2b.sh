#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u select_answers.py few-ground --grounded --readers fewshot >few-ground.log 2>&1
"$py" -u support.py few-ground few-ground-support >few-ground-support.log 2>&1
"$py" publish_fixed.py few-ground-support 2b >>few-ground-support.log
"$py" publish_local.py 2b two-before-training
while [[ ! -s adapt.csv ]]; do sleep 30; done
"$py" -u select_answers.py trained-ground --grounded --readers fewshot adapt >trained-ground.log 2>&1
"$py" -u support.py trained-ground trained-ground-support --reader-evidence adapt >trained-ground-support.log 2>&1
"$py" publish_fixed.py trained-ground-support 2b >>trained-ground-support.log
"$py" publish_local.py 2b two-after-training
