set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NTO_GPU_FRACTION=.78
while [[ ! -s nf4-compact/model/model.safetensors.index.json ]]; do
    if ! systemctl --user is-active --quiet nto-2b-training-precision; then exit 1; fi
    sleep 30
done
while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; do sleep 15; done
for k in 0 1 2 3 4; do
    "$py" -u restricted_reader.py "$k"
done
"$py" collect_restricted.py
"$py" publish_fixed.py restricted4 4b
"$py" four_stack.py --pairwise restricted-pair restricted4
"$py" support.py restricted-pair restricted-rank --reader-evidence restricted4 --rank-docs
"$py" publish_fixed.py restricted-rank 4b
