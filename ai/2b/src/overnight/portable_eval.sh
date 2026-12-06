set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
until kaggle datasets status shukuku/nto-private-archive-evaluation 2>/dev/null | grep -iq ready; do sleep 20; done
while true; do
    status=$(kaggle kernels status shukuku/nto-2b-portable-archive-weights 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then exit 1; fi
    sleep 35
done
until kaggle datasets status shukuku/nto-private-archive-reproduction 2>/dev/null | grep -iq ready; do sleep 15; done
kernel=shukuku/nto-2b-portable-archive-evaluation
previous=$(kaggle kernels status "$kernel" 2>&1 || true)
case "${previous,,}" in
    *kernelworkerstatus.running*|*kernelworkerstatus.queued*|*kernelworkerstatus.complete*) echo "$previous" ;;
    *'not found'*|*'404 client error'*) bash gpu_launch.sh kaggle/portable-run 32400 ;;
    *) echo "$previous" >&2; exit 1 ;;
esac
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/portable-output --force --file-pattern '(.*\.csv|.*\.json|.*\.txt|readings\.zip|.*\.log)$' || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/portable-output --force --file-pattern '(.*\.csv|.*\.json|.*\.txt|readings\.zip|.*\.log)$'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" collect_portable.py

"$py" fetch_portable_archive.py
"$py" finish_cloud_notebook.py
systemctl --user disable nto-2b-resume-cloud.service || true
