#!/bin/bash
set -eu
folder=$1
seconds=$2
while true; do
    message=$(kaggle kernels push -p "$folder" --accelerator NvidiaTeslaT4 -t "$seconds" 2>&1) || true
    if [[ "$message" == *"successfully pushed"* ]]; then echo "$message"; exit 0; fi
    if [[ "$message" != *"Maximum batch GPU session count"* ]]; then echo "$message" >&2; exit 1; fi
    echo "$(date -Is) waiting for a Kaggle GPU slot"
    sleep 120
done
