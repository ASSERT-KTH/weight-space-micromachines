#!/bin/bash
# usage: bash checks/seeds3/rebuild_code_py.sh [TARGET=checks/seeds3/code_py]
# Code tree of the pyT arm (run_seed.sh pyT_sK: plain RL with an external Python interpreter tool): the same build as
# rebuild_code_cpu.sh (seeds3 tree + loopcpu/, whose port5/data/train/items.jsonl holds the program-writing SFT items, and
# the repo's rl/library incl. pytool.py and the forced-token decode in lib_engine.py), into its own dir so the trees the
# running paper / CPU arms use (code, code_cpu) stay untouched. The mixed-task train / test jsonl are copied from a
# sibling seeds3 tree when one has them (run_seed.sh re-checks them against DATA_SHA256.txt either way).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
T=${1:-$HERE/code_py}
bash $HERE/rebuild_code_cpu.sh "$T"
for src in $HERE/code $HERE/code_cpu; do
  if [ -f $src/rl/library/mixed/train.jsonl ] && [ -f $src/rl/library/mixed/test.jsonl ]; then
    cp $src/rl/library/mixed/train.jsonl $src/rl/library/mixed/test.jsonl "$T/rl/library/mixed/"; break
  fi
done
[ -f "$T/loopcpu/port5/data/train/items.jsonl" ] || { echo "missing loopcpu/port5/data/train/items.jsonl in $T"; exit 2; }
echo "rebuilt $T (pyT)"
