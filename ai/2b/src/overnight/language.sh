set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
"$py" archive_language.py
"$py" four_stack.py --pairwise language-pair option-reader fewshot adapt judge language
"$py" support.py language-pair language-pair-support --reader-evidence adapt
"$py" publish_fixed.py language-pair-support 2b
