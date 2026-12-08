# loopcpu: a universal, variable-loop computer implant (working log)

Goal: a gated implant that reads operands (later a program) from tokens and/or the host's hidden states, runs a
compiled one-instruction CPU step in a loop until HALT or a step budget (host idle), and writes the result into the
residual stream with the latent-write writer. Plan, in order (each step can fail on its own):

1. Reproduce a slice of the repo on this cluster (latent write, calculator).
2. Latent-port ablation on the existing `(a*b)+c` latent-write implant: arms T, L, T+L, T+L-agree, L-shuf, L-mean.
3. Build the CPU (`cpu.py`, `interp.py`, `tests/test_cpu.py`), the halt loop, and a token-oracle end-to-end run.
4. Experiments: implied-operand and variable-step task families, all controls, cost as well as accuracy.
5. Optional RL (only after asking).

## Environment (NAISS Arrhenius)

| item | value |
|---|---|
| GPU | 1x NVIDIA GH200 120 GB (Hopper, sm_90; 97,871 MiB visible), driver 580.196.07 |
| CPU | Arm Grace (aarch64); login node is x86_64, so the venv is built on a GPU node |
| Python | 3.12.12 (uv-managed) |
| torch | 2.8.0+cu129 (aarch64 wheel; the cu128 index has no aarch64 build of 2.8.0) |
| transformers / tokenizers / triton / numpy | 4.56.2 / 0.22.2 / 3.4.0 / 2.2.6 |
| Slurm account | `ehpc-aif-2026pg01-1268-gpu` (then `naiss2026-3-261-gpu`), partition `gpu`, 1 GPU, 16 cores |
| storage | venv, HF cache and outputs in `/nobackup/proj/disk/assert-kth/personal/andre/` (not `/home`) |

Compute nodes reach the internet (Hugging Face and PyPI answered HTTP 200 from a GPU job).
Environment: `wsm-env/env.sh` (sourced by every job) and `wsm-env/build_env.sbatch` (one 45-min GPU job) live next to the
repo clone, outside git; copies are in `loopcpu/jobs/`. Jobs: `loopcpu/jobs/run.sbatch CMD ...` runs one command from the repo root; logs go to `logs/`
(git-ignored).

## Step 1: reproduction (2026-12-08)

Command: `bash loopcpu/jobs/repro_step1.sh` (one job per cell, same layers as `latent_write/run_all.sh`), commit
`ce65d7f`, jobs 6367605-6367614. Compare: `python loopcpu/compare_lw.py` (new `latent_write/out/` vs shipped
`latent_write/results/`).

### Latent write (n = 300 per cell)

| cell | job | wall time | vs shipped `results/*.json` |
|---|---|---|---|
| (a*b)+c mid, 0.6B | 6367606 | 4:10 | byte-identical |
| (a*b)+c hard, 0.6B | 6367607 | 3:57 | byte-identical |
| (a*b)-c mid, 0.6B | 6367608 | 5:14 | byte-identical |
| word problem "lost" mid, 0.6B | 6367605 | 4:59 | identical except one control: L18 mean writer at every span 1.0% -> 0.3% (2 items) |
| (a*b)+c mid, 1.7B | 6367609 | 4:54 | byte-identical |
| (a*b)+c hard, 1.7B | 6367610 | 4:15 | byte-identical |

So every published accuracy, follow rate, circuit check (0 mismatches), silent check (0 fired positions, logits
bit-identical) and residual check (non-slot positions bit-equal) reproduces exactly on GH200, including the refitted
writer banks. Headline (0.6B, (a*b)+c mid): plain 15.0, text oracle 98.0, L0 98.3, L4 99.0, L8 98.0, L12 96.0, L18 18.0.

### Calculator

| check | job | result |
|---|---|---|
| `tests/test_calc_circuit.py cuda` | 6367611 | 52,073 cases (exhaustive 0..59 x 4 ops, signed -40..39, 12k random, malformed), 0 wrong, PASS |
| `demo.py --device cuda` | 6367614 | 59283 * 914: implant writes 54184662 (exact; plain model 54000022); logits bit-identical before the first write and on no-trigger text |
| `demo.py --device cpu` (fp32, Grace) | 6368106 | same output and both bit-identity checks True; 2 min 41 s |
| `tests/test_calc_tokens.py 200 0` (calc_s4 through the frozen host, CPU fp32) | 6368207 | 200 expressions x 2 contexts: 400 exact, 0 wrong, 0 silent, 0 bad veto; PASS; 5 min 46 s |

**CPU thread pitfall.** Without `OMP_NUM_THREADS`, torch sizes its CPU pool from the whole node (288 Grace cores), not
the 16 cores Slurm grants, and CPU-side work thrashes: the first CPU demo (job 6367613) and `test_calc_tokens.py`
(job 6367612) were still running after 20 min and were cancelled. `env.sh` now sets
`OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`; with it the CPU demo takes 2 min 41 s.
