set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
"$py" compact_vocab.py
"$py" -u quantize_text.py
