#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
sock="$PWD/gguf/reader.sock"
"$py" -u letter_reader.py --socket "$sock"
"$py" publish_fixed.py letter-reader 4b
"$py" four_stack.py four-letters reader4-facts reader4-facts-calc letter-reader
"$py" support.py four-letters four-letter-support --reader-evidence letter-reader
"$py" publish_fixed.py four-letter-support 4b
