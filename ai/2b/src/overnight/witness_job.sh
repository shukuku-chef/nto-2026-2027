set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
if [[ ${1:-} != --resume ]]; then
    "$py" make_witness_inputs.py kaggle/witness-input/witness-candidates.json
    kaggle datasets create -p kaggle/witness-input
fi
until kaggle datasets status shukuku/nto-private-arithmetic-witnesses 2>/dev/null | grep -iq ready; do sleep 40; done
while [[ ! -s kaggle/four-output/four-nf4-4.csv ]] && systemctl --user is-active --quiet nto-2b-four-training && systemctl --user is-active --quiet nto-2b-student-after-shadow; do sleep 60; done
bash gpu_launch.sh kaggle/witness-judge 21600
touch kaggle/witness-started
kernel=shukuku/nto-2b-witness-reader
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/witness-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/witness-output --force
"$py" assemble_judge.py witness-model kaggle/witness-output
"$py" publish_fixed.py witness-model 2b
"$py" four_stack.py --pairwise witness-model-choice option-reader fewshot adapt witness-model language
"$py" support.py witness-model-choice witness-model-ranked --reader-evidence adapt --rank-docs
"$py" publish_fixed.py witness-model-ranked 2b
