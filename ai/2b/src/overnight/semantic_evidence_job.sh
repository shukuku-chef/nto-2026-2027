set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-event-location; do sleep 25; done
busy() {
    [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] ||
    pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python (weighted_compact|run_reserved_archive).py' >/dev/null
}
while true; do
    while busy; do sleep 20; done
    "$py" -u read_evidence.py &
    pid=$!
    paused=false
    while kill -0 "$pid" 2>/dev/null; do
        if busy; then kill "$pid" 2>/dev/null || true; paused=true; break; fi
        sleep 5
    done
    if [[ "$paused" == true ]]; then wait "$pid" || true; continue; fi
    wait "$pid"
    break
done
stage=three-source-semantic
"$py" support.py three-reads "$stage" --reader-evidence cloud-restricted4 --rank-docs --metric-weights --supporting-views cloud-restricted4-v1 cloud-restricted4-v2 --semantic-scores checks/semantic-sources.jsonl
"$py" publish_fixed.py "$stage" 4b
