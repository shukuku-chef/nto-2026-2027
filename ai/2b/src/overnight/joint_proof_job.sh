set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while systemctl --user is-active --quiet nto-2b-compact-program-pilot; do sleep 15; done
while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; do sleep 15; done
"$py" -u joint_proof.py --encode
"$py" publish_fixed.py joint-proof 4b
