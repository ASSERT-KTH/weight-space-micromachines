#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-1268-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -J wsm
#SBATCH -o /nobackup/proj/disk/assert-kth/personal/andre/weight-space-micromachines/logs/%x-%j.out
# Run one command from the repo root on one GH200, in the project-space venv.
# usage: sbatch [-J name -t T] loopcpu/jobs/run.sbatch CMD ARGS...
# Account: ehpc-aif-2026pg01-1268-gpu while it lasts, then naiss2026-3-261-gpu (override with sbatch -A).
set -u
source /nobackup/proj/disk/assert-kth/personal/andre/wsm-env/env.sh
cd "$WSM_ROOT"
echo "host $(hostname) job ${SLURM_JOB_ID:-} gpus ${CUDA_VISIBLE_DEVICES:-} commit $(git rev-parse --short HEAD) start $(date -Is)"
echo "cmd: $*"
"$@"; rc=$?
echo "exit $rc end $(date -Is)"; exit $rc
