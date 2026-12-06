set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
for name in student-combined student-only; do
    readers=(option-reader fewshot)
    if [[ "$name" == student-combined ]]; then readers+=(adapt); fi
    readers+=(judge language sentence)
    "$py" four_stack.py --pairwise "$name" "${readers[@]}"
    "$py" support.py "$name" "$name-ranked" --reader-evidence sentence --rank-docs
    "$py" publish_fixed.py "$name-ranked" 2b
done
