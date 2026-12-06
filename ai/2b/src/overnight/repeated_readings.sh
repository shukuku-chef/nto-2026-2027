set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NTO_GPU_FRACTION=.78
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
while [[ ! -s restricted4-metrics.json ]]; do
    if ! systemctl --user is-active --quiet nto-2b-evaluate-training-precision; then exit 1; fi
    sleep 45
done
"$py" -c 'import json,sys;sys.exit(0 if json.load(open("restricted4-metrics.json"))["CV"]>=40 else 1)' || exit 0
readers=(restricted4)
for view in 1 2; do
    for fold in 0 1 2 3 4; do "$py" -u restricted_reader.py "$fold" --view "$view"; done
    "$py" collect_restricted.py "$view"
    name="restricted4-v$view"
    "$py" publish_fixed.py "$name" 4b
    readers+=("$name")
    "$py" four_stack.py --pairwise --confidence "restricted-views-$view" "${readers[@]}"
    "$py" support.py "restricted-views-$view" "restricted-views-$view-ranked" --reader-evidence restricted4 --rank-docs
    "$py" publish_fixed.py "restricted-views-$view-ranked" 4b
done
