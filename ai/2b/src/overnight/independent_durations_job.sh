set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/cat-runtime:$PWD/onnx-runtime"
while systemctl --user is-active --quiet nto-resumed-strict-archive; do sleep 45; done
test -s kaggle/restricted-holdout-output/reserved-compact-metrics.json
busy() {
    [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] ||
    systemctl --user is-active --quiet nto-2b-reread-numbers ||
    pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python (weighted_compact|run_reserved_archive).py' >/dev/null
}
while true; do
    while busy; do sleep 25; done
    setsid "$py" -u independent_durations.py &
    pid=$!
    paused=false
    while kill -0 "$pid" 2>/dev/null; do
        if busy; then kill -- "-$pid" 2>/dev/null || true; paused=true; break; fi
        sleep 8
    done
    if [[ "$paused" == true ]]; then wait "$pid" || true; continue; fi
    wait "$pid"
    break
done
