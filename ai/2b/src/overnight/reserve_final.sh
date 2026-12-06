set -eu
while [[ ! -s kaggle/shadow-output/isolated-readers.zip ]]; do sleep 60; done
while [[ ! -e kaggle/witness-started ]] && systemctl --user is-active --quiet nto-2b-witness-reader; do sleep 60; done
if [[ ${1:-} != --outputs-only ]]; then bash gpu_launch.sh kaggle/isolated-judge 28800; fi
kernel=shukuku/nto-2b-reserved-answer-check
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/reserved-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/reserved-output --force
/home/ig/shukuku-lm/.venv/bin/python compare.py language-pair-rank-oof.csv kaggle/reserved-output/reserved-final.csv
