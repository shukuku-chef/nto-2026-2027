#!/bin/bash
set -eu
while systemctl --user is-active --quiet nto-2b-fewshot-night; do sleep 8; done
exec /home/ig/shukuku-lm/.venv/bin/python -u closed_reader.py >closed.log 2>&1
