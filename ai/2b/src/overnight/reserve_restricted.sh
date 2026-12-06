set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
# Give the cold GPU check first access to the next free slot.
until grep -qi 'successfully pushed' kaggle/restricted-cold.log kaggle/weighted-session.log; do sleep 45; done
bash gpu_launch.sh kaggle/restricted-holdout 14400
kernel=shukuku/nto-2b-controlled-archive-reader
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/restricted-holdout-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/restricted-holdout-output --force
while systemctl --user is-active --quiet nto-2b-repeat-readings; do sleep 45; done
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime" LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib OMP_NUM_THREADS=2
"$py" run_reserved_archive.py
