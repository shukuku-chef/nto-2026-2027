set -eu
kernel=shukuku/nto-2b-calculation-reader
folder=kaggle/calculation-output
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until rg -qi "successfully pushed" kaggle/reasoning.log; do sleep 25; done
until kaggle datasets status shukuku/nto-private-calculation-targets | grep -iq ready; do sleep 20; done
status=$(kaggle kernels status "$kernel" 2>&1 || true)
case "${status,,}" in
    *running*|*queued*|*complete*) ;;
    *'404 client error'*) bash gpu_launch.sh kaggle/program-four 21600 ;;
    *) echo "$status" >&2; exit 1 ;;
esac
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
"$py" collect_calculation.py "$folder"
"$py" publish_fixed.py calculation-specialist 4b
"$py" publish_fixed.py calculation-programs 4b
