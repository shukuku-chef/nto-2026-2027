set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" sparse_encoder.py count ../e5-fp16 data nf4-compact/e5-counts.npy
"$py" sparse_encoder.py pack ../e5-fp16/model.safetensors nf4-compact/e5-counts.npy nf4-compact/e5-sparse.safetensors
