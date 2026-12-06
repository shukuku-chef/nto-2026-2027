#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
while [[ ! -s closed.csv ]]; do sleep 15; done
"$py" publish_local.py compact compact-trained
while [[ ! -s reader4-facts.csv ]]; do sleep 20; done
"$py" publish_local.py 4b four-facts
while [[ ! -s reader4-reason.csv ]]; do sleep 20; done
"$py" publish_local.py 4b four-guided
while [[ ! -s reader4-expanded.csv ]]; do sleep 20; done
"$py" publish_local.py 4b four-expanded
while [[ ! -s reader4-decision.csv ]]; do sleep 20; done
"$py" publish_local.py 4b four-decision
