set -eu
kernel=shukuku/nto-2b-structured-reasoning
folder=kaggle/reasoning-output
until kaggle datasets status shukuku/nto-private-structured-reasoning-input | grep -iq ready; do sleep 15; done
bash gpu_launch.sh kaggle/reasoning 12600
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancel* ]]; then
        kaggle kernels output "$kernel" -p "$folder" --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p "$folder" --force
OPENBLAS_NUM_THREADS=1 /home/ig/shukuku-lm/.venv/bin/python score_reasoning.py "$folder/structured-reasoning.jsonl"
