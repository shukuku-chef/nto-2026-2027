set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]]; do sleep 15; done
test -s checks/joint-proof-inputs.jsonl.gz
gzip -t checks/joint-proof-inputs.jsonl.gz
"$py" -u train_proof_ranker.py 0 --steps 16 --epochs 1
"$py" -u train_proof_ranker.py 0
