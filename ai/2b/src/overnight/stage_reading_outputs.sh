set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
for v in 1 2; do
    until [[ -s "restricted-views-$v-ranked-metrics.json" && -s deploy/restricted-package.json ]]; do
        if ! systemctl --user is-active --quiet nto-2b-repeat-readings; then exit 0; fi
        sleep 45
    done
    "$py" package_readings.py "$v"
done
