set -eu
kernel=shukuku/nto-2b-archive-cpu-check
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancel* ]]; then
        kaggle kernels output "$kernel" -p kaggle/portable-cpu-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/portable-cpu-output --force
OPENBLAS_NUM_THREADS=1 /home/ig/shukuku-lm/.venv/bin/python finish_cpu_reader.py
