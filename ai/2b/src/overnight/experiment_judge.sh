set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
for name in graded graded-expression; do
    readers=(option-reader fewshot adapt)
    if [[ $name == graded-expression ]]; then readers+=(expression); fi
    "$py" four_stack.py --pairwise --judge-scores "$name" "${readers[@]}" judge
    "$py" support.py "$name" "$name-support" --reader-evidence adapt
    "$py" publish_fixed.py "$name-support" 2b
done
