#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
export LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib:/usr/local/lib/ollama:/usr/local/lib/ollama/cuda_v13
export GGML_BACKEND_PATH=/usr/local/lib/ollama/cuda_v13/libggml-cuda.so
while [[ ! -s kaggle/four-output/four-nf4-4.csv ]]; do sleep 40; done
while [[ ! -s reader4-expanded.jsonl ]] && systemctl --user is-active --quiet nto-2b-4b-night; do sleep 12; done
paused=0
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    if [[ "$paused" == 1 ]]; then systemctl --user thaw nto-2b-4b-night || true; fi
}
trap cleanup EXIT
if systemctl --user is-active --quiet nto-2b-4b-night && systemctl --user freeze nto-2b-4b-night; then paused=1; fi
sock="$PWD/gguf/adapter.sock"
for fold in 0 1 2 3 4; do
    if [[ -s "adapt4-$fold.csv" ]]; then continue; fi
    "$py" pack_adapter.py "kaggle/four-output/four-adapter-$fold" "gguf/adapt-$fold.gguf"
    if [[ -S "$sock" ]]; then rm -- "$sock"; fi
    /usr/local/lib/ollama/llama-server -m gguf/Qwen3.5-4B-UD-IQ2_M.gguf --lora "gguf/adapt-$fold.gguf" --host "$sock" --offline --no-webui --cache-ram 0 --ctx-checkpoints 0 --no-cache-idle-slots --no-cache-prompt -ngl 99 -np 2 -c 8192 -b 256 -ub 128 -t 2 -fa on >"gguf/adapter-$fold.log" 2>&1 &
    pid=$!
    until curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; do kill -0 "$pid"; sleep 3; done
    "$py" apply_adapter.py "$fold" --socket "$sock"
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    pid=
done
if [[ "$paused" == 1 ]]; then systemctl --user thaw nto-2b-4b-night; paused=0; fi
"$py" collect_adapters.py
"$py" publish_fixed.py adapt4 4b
"$py" four_stack.py --pairwise four-adapt-pair reader4-facts reader4-facts-calc reader4-reason adapt4
"$py" support.py four-adapt-pair four-adapt-rank --reader-evidence adapt4 --rank-docs
"$py" publish_fixed.py four-adapt-rank 4b
while [[ ! -s reader4-decision.csv ]] && systemctl --user is-active --quiet nto-2b-4b-night; do sleep 30; done
if [[ -s reader4-decision.csv ]]; then
    "$py" four_stack.py --pairwise four-stack-trained reader4-facts reader4-facts-calc reader4-reason reader4-expanded reader4-decision adapt4
    "$py" support.py four-stack-trained four-trained --reader-evidence adapt4 --rank-docs
    "$py" publish_fixed.py four-trained 4b
fi
