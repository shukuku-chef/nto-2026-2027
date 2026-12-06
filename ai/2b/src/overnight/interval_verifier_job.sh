set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-2b-answer-likelihood.service; do sleep 25; done
while true; do
    while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; do sleep 15; done
    "$py" -u verify_intervals.py &
    pid=$!
    paused=false
    while kill -0 "$pid" 2>/dev/null; do
        if [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; then
            kill "$pid" 2>/dev/null || true
            paused=true
            break
        fi
        sleep 7
    done
    if [[ "$paused" == true ]]; then wait "$pid" || true; continue; fi
    wait "$pid"
    break
done
"$py" publish_fixed.py interval-verifier 4b
