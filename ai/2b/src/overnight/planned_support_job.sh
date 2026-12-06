set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime"
while pgrep -af "^$py -u planned_search.py$" >/dev/null; do sleep 15; done
test -s checks/planned-search-lists.json
"$py" support.py token-pair-reranked planned-evidence --reader-evidence cloud-restricted4 --rank-docs --metric-weights \
    --supporting-views cloud-restricted4-v1 cloud-restricted4-v2 token-pair-final --semantic-scores checks/semantic-sources.jsonl \
    --planned-lists checks/planned-search-lists.json
"$py" publish_fixed.py planned-evidence 4b
