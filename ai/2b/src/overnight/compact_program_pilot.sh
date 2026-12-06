set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
if [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; then
    echo "Local pilot needs AC power"
    exit 1
fi
"$py" -u train_compact_program.py 0 --steps 4 --epochs 1
"$py" -u train_compact_program.py 0
