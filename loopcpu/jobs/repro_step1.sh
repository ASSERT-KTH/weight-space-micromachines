#!/bin/bash
# Plan step 1: reproduce the latent-write cells (as latent_write/run_all.sh, one job per cell) and the calculator checks.
# Run from the repo root on the login node; it only submits jobs.
set -e
mkdir -p logs latent_write/out
R=loopcpu/jobs/run.sbatch
L06=0,2,4,8,10,12,14,16,18,20,22; L17=0,2,4,8,10,12,14,16,18
sub() { sbatch --parsable "$@"; }
sub -J lw-lost-mid-06  -t 01:00:00 --export=ALL,LW_MODEL=Qwen/Qwen3-0.6B-Base $R python latent_write/run.py lost mid 0,2,4,8,10,12,14,16,18,20
sub -J lw-muladd-mid-06  -t 01:00:00 --export=ALL,LW_MODEL=Qwen/Qwen3-0.6B-Base $R python latent_write/run.py muladd mid $L06
sub -J lw-muladd-hard-06 -t 01:00:00 --export=ALL,LW_MODEL=Qwen/Qwen3-0.6B-Base $R python latent_write/run.py muladd hard $L06
sub -J lw-mulsub-mid-06  -t 01:00:00 --export=ALL,LW_MODEL=Qwen/Qwen3-0.6B-Base $R python latent_write/run.py mulsub mid $L06
sub -J lw-muladd-mid-17  -t 01:30:00 --export=ALL,LW_MODEL=Qwen/Qwen3-1.7B-Base,LW_CAP_GB=14 $R python latent_write/run.py muladd mid $L17
sub -J lw-muladd-hard-17 -t 01:30:00 --export=ALL,LW_MODEL=Qwen/Qwen3-1.7B-Base,LW_CAP_GB=14 $R python latent_write/run.py muladd hard $L17
sub -J calc-circuit -t 01:00:00 $R python tests/test_calc_circuit.py cuda
sub -J calc-tokens  -t 01:00:00 $R python tests/test_calc_tokens.py 200 0
sub -J calc-demo-cpu  -t 00:20:00 $R python demo.py --device cpu
sub -J calc-demo-cuda -t 00:20:00 $R python demo.py --device cuda
