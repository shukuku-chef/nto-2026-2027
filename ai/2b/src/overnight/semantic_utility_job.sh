set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-semantic-evidence; do sleep 25; done
test -s three-source-semantic-metrics.json
"$py" support.py utility-choice utility-semantic --reader-evidence cloud-restricted4 --rank-docs --metric-weights \
    --supporting-views cloud-restricted4-v1 cloud-restricted4-v2 --semantic-scores checks/semantic-sources.jsonl
"$py" publish_fixed.py utility-semantic 4b
"$py" utility_choice.py utility-semantic-selected --extra utility-semantic
"$py" publish_fixed.py utility-semantic-selected 4b
