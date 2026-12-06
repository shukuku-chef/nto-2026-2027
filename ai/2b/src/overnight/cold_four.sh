#!/bin/bash
set -eu
while [[ ! -s kaggle/shadow-output/isolated-readers.zip ]]; do sleep 45; done
export PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
export LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib:/usr/local/lib/ollama:/usr/local/lib/ollama/cuda_v13
export GGML_BACKEND_PATH=/usr/local/lib/ollama/cuda_v13/libggml-cuda.so
sock="$PWD/gguf/reader.sock"
if ! curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; then
    sock="$PWD/gguf/isolated.sock"
    /usr/local/lib/ollama/llama-server -m gguf/Qwen3.5-4B-UD-IQ2_M.gguf --host "$sock" --offline --no-webui --cache-ram 0 --ctx-checkpoints 0 --no-cache-idle-slots --no-cache-prompt -ngl 99 -np 2 -c 12288 -b 256 -ub 128 -t 2 -fa on --reasoning-budget 96 >gguf/isolated-server.log 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    until curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; do kill -0 "$pid"; sleep 3; done
fi
/home/ig/shukuku-lm/.venv/bin/python -u shadow_four.py --socket "$sock"
