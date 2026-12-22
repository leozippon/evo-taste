#!/usr/bin/env bash
# The machine comparison as a Zenith job, through job.sh:
#   bash scripts/zenith/compare.sh BASE_JSON
# Computes the problems of every family under the pinned OpenBLAS kernel, the blind ones through the self-test's seal
# (their own reference programs only, equivalence.py --blind), and compares them with BASE_JSON, the same computed on
# the Compute side. Neither file is kept, since the blind families' values must leave no copy: the job's own lives in
# /dev/shm and BASE_JSON is removed after the comparison.
set -u
base="$1"
out=/dev/shm/evotaste-equivalence.json
python scripts/zenith/equivalence.py compute "$out" --blind --builders 32 || { rm -f "$base" "$out"; exit 1; }
python scripts/zenith/equivalence.py compare "$base" "$out"
status=$?
rm -f "$base" "$out"
exit "$status"
