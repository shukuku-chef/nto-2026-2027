#!/bin/bash
set -eu
while systemctl --user is-active --quiet nto-2b-fewshot-night; do sleep 15; done
while systemctl --user is-active --quiet nto-2b-closed; do sleep 15; done
while systemctl --user is-active --quiet nto-2b-proof-reader; do sleep 8; done
while [[ ! -s gguf/weights.json ]]; do sleep 15; done
export LD_LIBRARY_PATH=/tmp/nto-a-nvidia620/usr/lib:/usr/local/lib/ollama:/usr/local/lib/ollama/cuda_v13
export GGML_BACKEND_PATH=/usr/local/lib/ollama/cuda_v13/libggml-cuda.so
sock="$PWD/gguf/reader.sock"
if [[ -S "$sock" ]] && ! curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; then
    rm -- "$sock"
fi
server=/usr/local/lib/ollama/llama-server
"$server" -m gguf/Qwen3.5-4B-UD-IQ2_M.gguf --host "$sock" --offline --no-webui --cache-ram 0 --ctx-checkpoints 0 --no-cache-idle-slots --no-cache-prompt -ngl 99 -np 2 -c 12288 -b 256 -ub 128 -t 2 -fa on --reasoning-budget 96 >gguf/server.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
until curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; do kill -0 "$server_pid"; sleep 3; done
py=/home/ig/shukuku-lm/.venv/bin/python
for mode in facts reason; do
    "$py" -u reader4.py --socket "$sock" --mode "$mode" >"gguf/$mode.log" 2>&1
    "$py" data/submission.py "reader4-$mode.csv" --questions data/test.csv --corpus data/corpus.parquet >>"gguf/$mode.log"
    "$py" compare.py ../arithmetic-dense-oof.csv "reader4-$mode-oof.csv" >>"gguf/$mode.log"
done
bash expanded.sh
