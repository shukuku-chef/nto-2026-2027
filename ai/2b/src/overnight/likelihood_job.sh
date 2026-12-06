set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/cat-runtime"
for k in 0 1 2 3 4; do
    while true; do
        while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; do sleep 15; done
        "$py" -u candidate_likelihood.py "$k" &
        pid=$!
        lost=false
        while kill -0 "$pid" 2>/dev/null; do
            if [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; then
                kill "$pid" 2>/dev/null || true
                lost=true
                break
            fi
            sleep 7
        done
        if [[ "$lost" == true ]]; then wait "$pid" || true; continue; fi
        wait "$pid"
        break
    done
done
"$py" collect_likelihood.py
"$py" four_stack.py --pairwise --confidence --score-file complete-answer-scores.json complete-answer-choice cloud-restricted4 cloud-restricted4-v1 cloud-restricted4-v2
"$py" support.py complete-answer-choice complete-answer-ranked --reader-evidence cloud-restricted4 --rank-docs
"$py" publish_fixed.py complete-answer-ranked 4b
