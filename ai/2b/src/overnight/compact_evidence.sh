set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
while [[ ! -s kaggle/student-output/sentence-4.csv ]] && systemctl --user is-active --quiet nto-2b-student-after-shadow; do sleep 60; done
if [[ ${1:-} != --outputs-only ]]; then bash gpu_launch.sh kaggle/compact-evidence 28800; fi
kernel=shukuku/nto-2b-compact-evidence-reader
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/compact-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/compact-output --force
"$py" check_four_training.py kaggle/compact-output compact-evidence
"$py" publish_fixed.py compact-evidence 2b
"$py" four_stack.py --pairwise compact-choice option-reader fewshot compact-evidence judge language
"$py" support.py compact-choice compact-evidence-rank --reader-evidence compact-evidence --rank-docs
"$py" publish_fixed.py compact-evidence-rank 2b
