set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false NTO_GPU_FRACTION=.74 PYTHONPATH="$PWD/cat-runtime"
while systemctl --user is-active --quiet nto-resumed-weighted; do sleep 45; done
test -s kaggle/weighted-output/weighted-metrics.json
while systemctl --user is-active --quiet nto-2b-interval-verifier; do sleep 30; done
for k in 0 1 2 3 4; do
    while true; do
        while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] || pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python run_reserved_archive.py' >/dev/null; do sleep 30; done
        "$py" weighted_compact.py "$k" &
        pid=$!
        paused=false
        while kill -0 "$pid" 2>/dev/null; do
            if [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] || pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python run_reserved_archive.py' >/dev/null; then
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
done
"$py" weighted_compact.py collect
"$py" publish_fixed.py weighted-compact 4b
"$py" four_stack.py --pairwise --confidence weighted-compact-choice weighted-compact
"$py" support.py weighted-compact-choice weighted-compact-ranked --reader-evidence weighted-compact --rank-docs
"$py" publish_fixed.py weighted-compact-ranked 4b
