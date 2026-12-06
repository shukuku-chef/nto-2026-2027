#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" -u prepare_gemma.py
kaggle datasets create -p kaggle/gemma-input
until kaggle datasets status shukuku/nto-private-standalone-reader 2>/dev/null | grep -iq ready; do sleep 30; done
for shard in even odd; do kaggle kernels push -p "kaggle/gemma-$shard" -t 28800; done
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
