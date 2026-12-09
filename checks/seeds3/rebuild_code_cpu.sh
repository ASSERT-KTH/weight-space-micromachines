#!/bin/bash
# usage: bash checks/seeds3/rebuild_code_cpu.sh [TARGET=checks/seeds3/code_cpu]
# The seeds3 code tree (rebuild_code.sh) plus loopcpu/ (the universal CPU, minic and the tool programs) and the CPU-aware
# rl/library (cpu_tools.py, lib_engine taking implant state from state_tensors()). Used by run_seed.sh m1mCPU_sK with
# S3_CODE=<this tree>. Run outputs (runs/, loopcpu/out/) are not copied.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); WSM_ROOT=${WSM_ROOT:-$(cd $HERE/../.. && pwd)}
T=${1:-$HERE/code_cpu}
[ -e "$T" ] && { echo "$T exists; remove it or give a new dir"; exit 2; }
mkdir -p "$T"
for d in bbh_generic data ifeval micromachines rl; do rsync -a --exclude 'runs/' --exclude '__pycache__' "$WSM_ROOT/$d" "$T/"; done
rsync -a --exclude '__pycache__' --exclude '/loopcpu/out/' "$WSM_ROOT/loopcpu" "$T/"
mkdir -p "$T/rl/library/_repo_stale"
for f in common engine fastqwen implant; do mv "$T/rl/library/$f.py" "$T/rl/library/_repo_stale/"; done
cp -r "$HERE/code_overlay/." "$T/"
mkdir -p "$T/rl/wiring/runs/sft3_W3e_lr1e-2"
cp "$WSM_ROOT/rl/results/wiring/H100/sft3_W3e_lr1e-2/links_final.pt" "$T/rl/wiring/runs/sft3_W3e_lr1e-2/"
echo "rebuilt $T"
