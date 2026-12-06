set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-planned-support; do sleep 20; done
test -s planned-search.csv
"$py" grounded_numbers.py --rich --base-stem token-pair-reranked --append-retrieval planned-search --output planned-numeric
"$py" publish_fixed.py planned-numeric 4b
"$py" utility_choice.py planned-answer-choice --base token-pair-reranked --extra planned-numeric
"$py" publish_fixed.py planned-answer-choice 4b
