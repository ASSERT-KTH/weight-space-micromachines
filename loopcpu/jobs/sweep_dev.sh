#!/bin/bash
# Step 2e dev sweep: every channel arm at R in {4,8,12} (LoRA arms also beta in {0.3,1,3}), end to end at L in {4,8,12}
# with L >= R; plus the frozen-port transfer grid on dev. Both models. Outputs in loopcpu/out/sweep.
cd /nobackup/proj/disk/assert-kth/personal/andre/weight-space-micromachines
OUT=loopcpu/out/sweep; mkdir -p $OUT
export LW_CAP_GB=80   # a whole GH200 per job; the KL softmax over the vocabulary does not fit the 12 GB default
for M in Qwen3-0.6B-Base Qwen3-1.7B-Base; do
  t=${M:6:4}
  LW_MODEL=Qwen/$M LC_OUT=$OUT sbatch -J dev-transfer-$t -t 03:00:00 loopcpu/jobs/run.sbatch python loopcpu/run_transfer.py --split dev
  for R in 4 8 12; do
    LW_MODEL=Qwen/$M LC_OUT=$OUT sbatch -J dev-newdim-R$R-$t -t 02:00:00 loopcpu/jobs/run.sbatch \
      python loopcpu/run_channel.py --arm newdim --R $R --Ls 4,8,12
    for A in newdim_lora quiet_lora random_lora; do for B in 0.3 1 3; do
      LW_MODEL=Qwen/$M LC_OUT=$OUT sbatch -J dev-$A-R$R-b$B-$t -t 02:30:00 loopcpu/jobs/run.sbatch \
        python loopcpu/run_channel.py --arm $A --R $R --beta $B --Ls 4,8,12
    done; done
  done
done
