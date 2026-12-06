set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-semantic-evidence; do sleep 15; done
test -s three-source-semantic-metrics.json
"$py" support.py token-pair-final token-pair-reranked --reader-evidence cloud-restricted4 --rank-docs --metric-weights \
    --supporting-views cloud-restricted4-v1 cloud-restricted4-v2 token-pair-final --semantic-scores checks/semantic-sources.jsonl
"$py" publish_fixed.py token-pair-reranked 4b
"$py" merge_duration_answers.py --base token-pair-reranked --reader event-pair-evidence --output token-reranked-calendar --use-current-duration-answers
"$py" publish_fixed.py token-reranked-calendar 4b
