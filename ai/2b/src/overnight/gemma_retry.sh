set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
for shard in even odd; do
    kernel="shukuku/nto-2b-alternative-$shard"
    while true; do
        status=$(kaggle kernels status "$kernel" 2>&1 || true)
        if [[ "${status,,}" == *complete* || "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then break; fi
        sleep 60
    done
    kaggle kernels push -p "kaggle/gemma-$shard" -t 28800
done
for shard in even odd; do
    kernel="shukuku/nto-2b-alternative-$shard"
    while true; do
        status=$(kaggle kernels status "$kernel" 2>&1 || true)
        echo "$(date -Is) $status"
        if [[ "${status,,}" == *complete* ]]; then break; fi
        if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
            kaggle kernels output "$kernel" -p "kaggle/gemma-$shard-output" --force || true
            exit 1
        fi
        sleep 60
    done
    kaggle kernels output "$kernel" -p "kaggle/gemma-$shard-output" --force
done
"$py" collect_gemma.py
"$py" publish_fixed.py gemma gemma
"$py" four_stack.py --pairwise gemma-pair gemma
"$py" support.py gemma-pair gemma-pair-support --reader-evidence gemma
"$py" publish_fixed.py gemma-pair-support gemma
