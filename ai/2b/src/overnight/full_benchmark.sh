#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
if [[ ${1:-} != --resume ]]; then
    "$py" package_full.py
    "$py" publish_full_inputs.py
    kaggle datasets create -p kaggle/full-input
fi
until kaggle datasets status shukuku/nto-private-ensemble-components 2>/dev/null | grep -iq ready; do sleep 30; done
while systemctl --user is-active --quiet nto-2b-witness-reader; do sleep 45; done
while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] && ! grep -qi 'successfully pushed' kaggle/weighted-session.log; do sleep 30; done
bash gpu_launch.sh kaggle/full-benchmark 25200
kernel=shukuku/nto-2b-full-cold-benchmark
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/full-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/full-output --force
"$py" data/submission.py kaggle/full-output/cold-ensemble.csv --questions data/test.csv --corpus data/corpus.parquet
