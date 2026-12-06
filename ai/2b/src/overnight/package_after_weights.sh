set -eu
while [[ ! -s nf4-compact/source.json ]]; do
    if ! systemctl --user is-active --quiet nto-2b-training-precision; then exit 1; fi
    sleep 30
done
while [[ ! -s restricted4-oof.csv && ! -s kaggle/portable-output/restricted4-oof.csv ]]; do
    if ! systemctl --user is-active --quiet nto-2b-evaluate-training-precision; then exit 1; fi
    sleep 30
done
if [[ ! -s restricted4-oof.csv && -s kaggle/portable-output/portable-package.json ]]; then exit 0; fi
if [[ ! -s restricted4-oof.csv ]]; then export NTO_READER_TABLES="$PWD/kaggle/portable-output"; fi
exec /home/ig/shukuku-lm/.venv/bin/python package_restricted.py
