set -eu
sock="$PWD/gguf/check-adapter.sock"
export LD_LIBRARY_PATH=/usr/local/lib/ollama
/usr/local/lib/ollama/llama-server -m gguf/Qwen3.5-4B-UD-IQ2_M.gguf --lora gguf/adapt-0.gguf --host "$sock" --offline --no-webui --cache-ram 0 -ngl 0 -np 1 -c 768 -b 128 -ub 64 -t 2 >gguf/adapter-smoke.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
until curl -sf --unix-socket "$sock" http://localhost/health >/dev/null; do kill -0 "$server"; sleep 2; done
curl --max-time 120 -sf --unix-socket "$sock" -H 'Content-Type: application/json' --data '{"prompt":"2+3=","n_predict":2,"temperature":0}' http://localhost/completion >checks/adapter-smoke.json
python -c 'import json; d=json.load(open("checks/adapter-smoke.json")); assert d["tokens_predicted"]>0; print("native adapter",d["tokens_predicted"])'
