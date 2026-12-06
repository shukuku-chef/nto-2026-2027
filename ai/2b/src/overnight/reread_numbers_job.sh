set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export NTO_GPU_FRACTION=.74 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-semantic-evidence; do sleep 25; done
busy() {
    [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] ||
    pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python (weighted_compact|run_reserved_archive).py' >/dev/null
}
for k in 0 1 2 3 4; do
while true; do
    while busy; do sleep 20; done
    "$py" -u reread_numbers.py "$k" &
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
done
"$py" reread_numbers.py collect
"$py" four_stack.py --pairwise --confidence reread-number-choice cloud-restricted4 cloud-restricted4-v1 cloud-restricted4-v2 reread-number
"$py" support.py reread-number-choice reread-number-ranked --reader-evidence cloud-restricted4 --rank-docs --metric-weights --supporting-views cloud-restricted4-v1 cloud-restricted4-v2 reread-number
"$py" reread_numbers.py finalize
"$py" publish_fixed.py reread-number-final 4b
