#!/bin/bash
# Step 4 dev runs, both hosts: probe fit (+ writer bank) -> R x L grids (single, two); base arms in parallel.
# usage: bash loopcpu/jobs/step4_dev.sh   (from the repo root)
set -eu
export LW_CAP_GB=80
for M in Qwen/Qwen3-0.6B-Base Qwen/Qwen3-1.7B-Base; do
  t=$(basename $M | sed 's/Qwen3-//;s/-Base//')
  p=$(sbatch --parsable --export=ALL,LW_MODEL=$M -J s4probe-$t -t 02:00:00 loopcpu/jobs/run.sbatch python loopcpu/run_step4.py --stage probe --split dev)
  sbatch --export=ALL,LW_MODEL=$M -J s4base-$t -t 03:00:00 loopcpu/jobs/run.sbatch python loopcpu/run_step4.py --stage base --split dev
  for mode in single two; do
    sbatch --dependency=afterok:$p --export=ALL,LW_MODEL=$M -J s4grid-$mode-$t -t 12:00:00 loopcpu/jobs/run.sbatch \
      python loopcpu/run_step4.py --stage grid --split dev --mode $mode
  done
done
