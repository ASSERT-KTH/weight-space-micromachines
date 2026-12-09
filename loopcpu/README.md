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

## Step 2: latent port on the (a*b)+c implant (2026-12-08)

Code: `tasks.py` (buckets), `hreader.py` (probes, snap, compiled mux circuit, implant, Python reference),
`run_port.py` (harness), `summarize_port.py`; test `tests/test_port_circuit.py`. Jobs: 6368678 (circuit test +
smoke), 6368769 (smoke), **6368876** (0.6B, 8.6 min), **6368877** (1.7B, 10.4 min), commit `ba5aab2`.
Command: `python loopcpu/run_port.py` (defaults: L in {4, 8, 12}, R in {0, 2, ..., 12}, 4,000 fit prompts,
tau in {0, ..., 0.5}). Full tables: `results/port_Qwen3-0.6B-Base.md`, `results/port_Qwen3-1.7B-Base.md` (JSON next to
them; fitted probes and writers are refitted on every run and not shipped).

**Design.** The same 300 test triples as the shipped cell, in three buckets with the shipped literal 4-shot prefix:
literal `(23*6)+35`, implied `(twenty-three*six)+35` (both operands as words), mixed `(23*six)+35` (one operand as
words; 146 a-words / 154 b-words). Words change the token count inside the parentheses (3-5 here, vs 4) and `*` merges
with some words (`*s`,`ix`), so the port anchors on `)+`: it fires when ` (` sits 4-9 tokens before `)+` with a `*`
token in between, reads the operands at block R at the token before `)+` (chosen over `)+` itself on held-out probe
accuracy), and writes P into the 4 tokens before `)+` (for literal items, exactly the shipped slots; one writer bank
for every bucket). Port = one ridge probe per digit (a tens, a units, b; 30 one-hot targets), fitted at every `)+` of
4,000 prompts whose 4 shots are random items in random forms; snap = argmax per digit; abstain if top-1 minus top-2
< tau. Mux in hdl: per operand, the token value if that operand is written as two (one) digits, else the port value.

**Result (Qwen3-0.6B-Base, write L = 8, read R = 2, tau = 0; accuracy %, n = 300 per bucket):**

| arm | literal | implied | mixed |
|---|---:|---:|---:|
| plain | 15.0 | 4.7 | 7.3 |
| text oracle `(P)+c` | 98.0 | 98.0 | 98.0 |
| T (token reader = shipped implant) | 98.0 | 5.7 | 8.3 |
| L (port only) | 98.0 | 98.3 | 98.7 |
| T+L (token if literal, else port) | 98.0 | 98.3 | 98.7 |
| T+L-agree | 98.0 | 98.3 | 98.7 |
| L-mean (mean value code where L fires) | 0.0 | 0.0 | 0.0 |
| L-shuf: output follows the scrambled P' + c | 48.0 | 48.3 | 48.3 |

L-shuf fires on the 50.7% of items whose scrambled P' still has 3 digits, so the output follows the scrambled value in
about 95% of the items where it is written. Qwen3-1.7B-Base (same L, R): T+L 97.3 / 98.0 / 97.7 vs T 97.3 / 11.3 / 15.3,
plain 26.3 / 10.3 / 18.3, L-shuf follows 42-45%.

Step-2 pass criteria (hand-off): L beats T on implied items (98.3 vs 5.7): **yes**. T+L best overall: **yes, tied with
L** (the probe is exact on these items, so L loses nothing on literal ones; the expected "L loses exactness on literal"
did not show up). L-shuf output follows the scrambled value well above chance: **yes** (48% of all items; the plain host
gives the scrambled answer on 0.7-1.3%, the unscrambled port on 0%).

Other findings:
* Probes: all three digits right on 100% of test queries at every R from 2 to 10, in every bucket, on both hosts
  (R = 0 is the `)+`/last token's own embedding: 1-7%). Number words are linearly readable by block 2.
* R x L: on 0.6B, T+L on implied is 99.0 (L 4), 98.3 (L 8), 97.0 (L 12) for any R >= 2; the write layer, not the read
  layer, sets the ceiling, as in latent_write.
* Probe fitted at the query only (the first version): 96-97% at 4,000 fit prompts, but 76-78% at 400 (smoke run),
  because L also writes at the few-shot spans, where that probe was never fitted. Fitting at every span fixed it.
* Few-shot spans: the probe reads 2 of the 4 fixed shots right. The other two are `(25*3)` and `(13*3)`: products 75
  and 39, so b = 3 never occurs in the 3-digit layout the probe is fitted on. T is silent on those shots; L writes a
  wrong 3-digit value there (no visible cost on the query).
* Abstention: the probes' margins on test items are large, so tau up to 0.5 changes nothing on the test buckets.
* **Silent check, one failure mode:** on the near miss `(d*ddd)+c` (1-digit times 3-digit), T never fires, but L and
  T+L write on 32/50 prompts at tau = 0 and 13/50 at tau = 0.5 (0.6B). All other silent sets (no parens, `)*`,
  `(a+b)*c`, free text, `(P)+c` oracle text): 0 writes, logits bit-identical. A larger tau, or a layout check in the
  trigger, is the next fix.
* Exactness: compiled mux vs Python reference 0 slot / 0 value mismatches over 26,400 (0.6B) and 30,000 (1.7B)
  reference slots; positions not written are bit-identical entering block L.

Disclosures: implied operands here are only number words, which the host reads early and perfectly; world-knowledge
and worked-out operands (the harder implied families in the plan) are not tested yet. The port reads at the token
before `)+` and the write goes to that token and the 3 before it in the same prefill pass (non-causal, prefill only, as
latent_write). Probes and writer banks are fitted (closed-form ridge); the mux, P = a*b and the gate are compiled; the
snap (argmax + margin) is a torch op. The main read layer R was picked on the probes' held-out fit split; the R x L grid
reports every cell.

## Step 2b: does the port transfer? And is there an unused channel to write to? (2026-12-08)

Two questions about making the port general: (1) a probe fitted only on digits and number words, applied without
refitting to operands that are in no token; (2) a hand-chosen code in a residual subspace the host barely uses, so the
port could be fixed and the host trained to write to it (the ABI route, which needs training: not started).

### Transfer (`run_transfer.py`, `tasks.transfer_sets`, results in `results/transfer_*.md`)

Test sets, 300 items each: `words` (step-2 implied bucket), `heldout_num` (a = 17 or 23, never in any probe's fit),
`templates` (new wordings, probe only), `wk_a/b` ("the number of holes on a golf course"), `ref_a/b` ("Ben has 27
cards and 21 marbles. What is (Ben's marbles*9)+96?"), `comp_a/b` ("Eva had 18 cards and found 4 more. ... (Eva's
cards*7)+95"). Two probes: **base** (digits and words only, the zero-shot port) and **ref** (base data plus wk / ref /
comp items built from other facts, names and things: is the value linearly readable at all?). The trigger window is now
a parameter (kmax 16 for phrases up to 15 tokens; circuit test 0 mismatches at kmax 9 and 16).
Controls: the host answers 33/38 (0.6B) and 34/38 (1.7B) facts when asked directly; with the operands written as
digits, the token reader solves every set (`resolved_T` 84-99%).

End to end, T+L, base probe, best cell (0.6B / 1.7B):

| set | plain | T+L base | T+L ref | resolved_T |
|---|---|---|---|---|
| words | 4.7 / 10.3 | 92.7 / 96.0 | 92.7 / 95.7 | 98.0 / 97.3 |
| heldout_num | 3.7 / 18.0 | 74.7 / 93.3 | 74.7 / 89.3 | 96.7 / 96.7 |
| wk_a, wk_b | ~1-2 | <= 12, <= 3 | <= 8, <= 2 | 96-99 |
| ref_a, ref_b | 1-5 | <= 9, <= 2 | <= 17, <= 2 | 84-93 |
| comp_a, comp_b | 1-3 | <= 7, <= 2 | <= 10, <= 2 | 90-93 |

Findings:
* **Surface form transfers, meaning does not.** New wordings: the base probe reads 100% at R8 (both models). Unseen
  numbers: 75% (0.6B) and 93% (1.7B) end to end, so the digit code is partly compositional (17 = tens 1 + units 7, both
  seen elsewhere). World-knowledge, bound and computed operands: the zero-shot port is near chance.
* **The value is not there to read, at the operand position, by block 16.** Even the ref probe, trained on these
  kinds of items, reads at most 36% (1.7B ref_a, R12) and mostly under 25%. So this is not a port-generalization
  failure: the host has not resolved "Ben's marbles" into 21 at that token.
* **It resolves some of them late, at the answer position.** Probing the last prompt token: bound values become
  readable in deep blocks (1.7B, R24: ref_a 78% zero-shot base probe, 96% ref probe; ref_b 47% / 84%); 0.6B is weaker
  (ref_a 46% / 70%). World-knowledge b is partly there (ref probe ~40%); world-knowledge a and computed values are
  not linearly readable anywhere we looked (<= 30%). The host does not do "had 18, found 4" arithmetic unprompted.
* Consequence for the design: a port for bound operands has to read deep (block ~24 of 28) at the end of the prompt,
  which a same-pass write at L = 8 cannot use. That is the loop's job: pass 1 reads late, pass 2 writes early (or
  the value goes back in as text). Computed operands need the host to be asked for them first.
* The `words` row is ~6 points under step 2 because these probes never saw a = 17 or 23 and the words set contains
  such items (its first item is twenty-three*six).

Caveats: the ref probe for `wk_a` is not a fair ceiling, because its fit facts (values 12, 15, 20, 26) and test facts
(13, 14, 16, 18, 24, 28) share no values. Probes are linear; a nonlinear readout might find more.

### Is there an unused direction? (`dark.py`, results in `results/dark_*.md`)

Read gain of a direction = how strongly all readers after block 4 (Q, K, V, gate, up with their RMSNorm gains, and the
LM head) project onto it. Natural occupancy = covariance of the residual entering block 4 over task prompts and text.
* **No direction is unread.** The weakest 1% of directions still get 0.48 (0.6B) / 0.55 (1.7B) of the median read
  gain; fewer than 1% of directions are read more weakly than that. So "unused" can only mean "quiet and weakly read".
* **There is a quiet subspace.** 64 directions chosen to be both weakly read and quiet carry 2.4% (0.6B) / 1.4% (1.7B)
  of an average direction's natural variance, at half the read gain.
* **A hand-written code there works.** 30 fixed orthonormal directions (a tens, a units, b), no fitting; write
  alpha * ||h|| * code at the operand token entering block 4; decode by fixed projection, mean removed, argmax:

  | write (0.6B) | decode @5 / @8 / @12 / @16 | answer KL | every-token write: text KL / top-1 kept |
  |---|---|---|---|
  | quiet, alpha 0.1 | 100 / 66 / 18 / 4 | 0.0009 | 0.38 / 82% |
  | quiet, alpha 0.25 | 100 / 100 / 85 / 46 | 0.0022 | 0.77 / 70% |
  | random, alpha 0.25 | 100 / 33 / 1 / 2 | 0.0016 | 1.68 / 42% |
  | most-read, alpha 0.25 | 100 / 15 / 0 / 0 | 0.0014 | 3.12 / 24% |

  The quiet subspace keeps the code 4+ blocks longer. A dense write there costs 2.2x less than in a random subspace
  and 4x less than in the most-read one (1.7B: 1.4x and 3x, same ordering). No write: decode 0%.
* **A sparse write is cheap anywhere, a dense one nowhere.** One written token changes the answer's next-token
  distribution by KL <= 0.006 at alpha <= 0.5 in every subspace (answer top-1 kept 96-100%). Writing every token,
  even in the quiet subspace at alpha 0.1, changes 11-18% of next-token argmaxes. So the channel suits a port that is
  written at a few tokens (the operands), not an always-on bus.
* What this does not show: that the host can learn to write there. That needs training (route 2 / RL), which is not
  started.

## Step 2c: train the host to write into a fixed channel (2026-12-08)

`run_channel.py`, results in `results/channel_R8.md` (+ per-arm JSON). The port reading is hand-written and fixed;
what is trained is the writer. Read at the operand token (the token before `)+`) entering block R = 8; 30 logits.

| arm | what is trained | port readout (fixed) |
|---|---|---|
| newdim | new output rows on o_proj / down_proj of blocks 0-7 into an extra 30-dim channel; host frozen | identity on the new channel |
| newdim_lora | the same + rank-8 LoRA on q,k,v,o,gate,up,down of blocks 0-7 | identity on the new channel |
| quiet_lora | LoRA only | projection on 30 quiet-subspace directions (dark.py criterion), mean removed, 1 learned temperature |
| random_lora | LoRA only | the same on 30 random directions |

Loss: cross entropy per digit group at every `)+` span + 1.0 * KL(frozen || trained) on the task prompts and on
host-sampled text. 3 epochs over 5,700 prompts (half digits / words, half world-knowledge, bound and computed items
built from the fit half of facts, names and things), AdamW 1e-3. Test: the other half of facts, names and things;
a = 17 / 23 never trained. Single seed. About 8 min per arm on one GH200.

Read accuracy, held-out (0.6B / 1.7B):

| arm | heldout_num | wk_b | ref_a | ref_b | comp_b | wk_a, comp_a | text KL | (P)+c trained (frozen 93.7 / 92.3) |
|---|---|---|---|---|---|---|---|---|
| newdim | 33 / 32 | 2 / 3 | 20 / 23 | 5 / 6 | 6 / 3 | <= 9 | 0 (bit-identical) | 93.7 / 92.3 |
| newdim_lora | 86 / 100 | 64 / 62 | 74 / 83 | 45 / 69 | 25 / 27 | <= 12 | 0.053 / 0.043 | 93.0 / 88.0 |
| quiet_lora | 86 / 100 | 32 / 35 | **98** / 64 | 46 / 44 | 26 / 22 | <= 9 | 0.031 / 0.020 | 90.3 / 91.3 |
| random_lora | 63 / 100 | 20 / 33 | 65 / 57 | 33 / 30 | 24 / 24 | <= 11 | 0.044 / 0.024 | 92.7 / 91.3 |

Findings:
* **Training the host is what generalizes.** The frozen-host add-on fits the training spans (93.5% val) but stays at
  linear-probe level on held-out names, things and facts (bound a 20-23%). With LoRA, the host learns to put the
  bound value at the operand token: 0.6B quiet_lora reads held-out bound a 98.3% (end to end 88.0%, plain host 4.7%).
* **New dimension vs quiet subspace.** On 1.7B the new dimension reads best on every hard set (bound a 83, bound b
  69, world-knowledge b 62); on 0.6B quiet wins on bound a (98 vs 74) and ties on bound b. The quiet subspace beats a
  random one in every cell, at equal or lower harm (agrees with dark.py).
* **The new dimension is not free once the host is trained.** Its channel costs nothing by itself (bit-identical
  logits with the rows alone), but newdim_lora has the highest text KL (0.043-0.053) and the largest (P)+c drop on
  1.7B (92.3 -> 88.0). The rows read the host's own attention and MLP activations, so LoRA reshapes activations the
  host also uses; in quiet_lora the LoRA is pushed toward directions little else reads.
* **Still unsolved:** computed operands (comp_b 22-27% against a 17% chance floor for b; comp_a <= 12%): the host
  does not do the arithmetic in 8 blocks. World-knowledge a: 0% in every arm. Its fit and test facts share almost no
  values (fit 12, 15, 20, 26; test 13, 14, 16, 18, 24, 28), so the channel would have to emit digit pairs it never
  produced in that context.
* **End to end lost more on b-operands than reading did** (1.7B newdim_lora bound b: read 69, end to end 17). Cause and
  fix: see step 2d.

Harm cost of every LoRA arm: 5-9% of next-token argmaxes change on held-out host text (beta = 1, not swept).

## Step 2d: write the whole span (2026-12-08)

The shipped write covers the 4 tokens before `)+` and makes them read as the oracle's ` (` + P. Tokens further left
inside the parentheses stay, so the host sees ` (23 (138)+30` for `(23*Ben's stamps)+30`.

Text proxy (`textproxy.py`, `results/textproxy_*.json`; the host given that text, no implant), host accuracy, 0.6B / 1.7B:

| leftover written as | literal | wk_a | wk_b | ref_a | ref_b |
|---|---|---|---|---|---|
| kept (current write) | 97 / 99 | 87 / 89 | 8 / 8 | 84 / 73 | 5 / 3 |
| `0`s, P right-aligned (` (00138)`) | 40 / 89 | 0 / 0 | 0 / 0 | 2 / 8 | 0 / 0 |
| ` x` | 97 / 99 | 6 / 9 | 3 / 7 | 48 / 22 | 51 / 2 |
| ` (` | 97 / 99 | 97 / 95 | 96 / 93 | 92 / 81 | 91 / 87 |
| ` the` | 97 / 99 | 95 / 95 | 96 / 98 | 89 / 94 | 92 / 94 |
| clean ` (P)+c` | 98 / 99 | 98 / 98 | 98 / 100 | 94 / 92 | 94 / 95 |

So the literal `a` left in the span is what breaks b-operands, and a ` the` filler is nearly as good as clean text.

The fix (`hreader.build_port_circuit(..., nslot=15)`, `fillbank.py`): the circuit gets slots up to 15 tokens before
`)+`; a slot beyond the 4th fires only inside the nearest span (no ` (` between it and `)+`); its lookahead window
grows to 15. Slots 1-4 keep the shipped bank (` (` + P, fitted on plain `(P)+c` text); slots 5-15 use a bank fitted
on ` ( the the ... (P)+c` text (frozen host, pooled over filler lengths). Circuit vs Python reference: 0 mismatches
(test_port_circuit, nslot 4 / 8 / 15). Evaluated on the saved step-2c channels (no retraining).

End to end, T+L, 4-slot write -> whole-span write (all rows of `results/channel_R8.md`):

| arm | literal | words | wk_b | ref_a | ref_b | comp_b |
|---|---|---|---|---|---|---|
| 0.6B newdim_lora | 98.0 -> 98.0 | 93.0 -> 93.0 | 35.0 -> 63.0 | 67.3 -> 68.7 | 13.0 -> 40.7 | 13.0 -> 24.3 |
| 0.6B quiet_lora | 98.3 -> 98.3 | 94.3 -> 94.3 | 17.0 -> 31.0 | 88.0 -> 90.0 | 19.0 -> 42.7 | 13.0 -> 24.7 |
| 1.7B newdim_lora | 97.3 -> 97.3 | 97.7 -> 97.7 | 22.7 -> 61.0 | 65.3 -> 66.0 | 17.0 -> 62.3 | 7.0 -> 22.7 |
| 1.7B quiet_lora | 98.3 -> 98.3 | 97.7 -> 97.7 | 10.7 -> 37.3 | 51.0 -> 53.3 | 14.0 -> 41.3 | 7.7 -> 20.3 |

No cell drops by more than 0.3 points; b-operands now reach their read accuracy (1.7B newdim_lora wk_b: read 62.0,
end to end 61.0; ref_b 69.0 / 62.3).

Disclosures: the first version refitted all 15 slots on the filler text, and it cost a-operands up to 33 points
(0.6B quiet_lora ref_a 88.0 -> 55.0 with the filler only over digits and `*`, 66.7 over every token): the refit
` (` + P slots, fitted with fillers in front, are what hurt. Keeping the shipped bank on slots 1-4 removed the loss.
That bank split, the ` the` filler (picked with the text proxy, which uses the test items) and a symbol-only variant
(`fillmix_sym`, equal to the 4-slot write on a-operands, recorded in the JSON) were chosen after seeing these test
sets; no numeric parameter was tuned. The written ` the` vectors are a pooled fit, not exact per span length.

## Step 2e: dev / test split (2026-12-09)

Every choice in steps 2b-2d (read layer R, write layer L, filler, bank split, arm settings) was made looking at the
`tasks.transfer_sets` items, so those are **dev** sets from here on (`split="dev"`, byte-identical to the old sets).
A new **test** split (`split="test"`) uses pools nothing has seen: 14 new world-knowledge facts for a and 17 for b, each answered correctly by both hosts in a pre-test knowledge check
(`FACTS_A_TEST`, `FACTS_B_TEST`, e.g. "pounds in a stone", "bits in a byte"), new names and things (Max, Ivy, Dan, Liz;
shirts, rocks, cups, keys), held-out numbers a = 19 / 27, four new templates, and fresh literal / words triples.

**Leak found and fixed.** Before this step, `tasks.transfer_fit_items` did not exclude 17 and 23: 261 of the 3000
extra training items had a = 17 or 23 (as digits in b-items, as bound or computed values in a-items). So the
`heldout_num` column of the step-2b *reference* probe and of every step-2c / 2d channel arm is not a clean
unseen-number test (the step-2 / 2b *base* probe, fitted on digits and words only, did exclude them). From this step
on no fit or training item has a in `HOLD_ALL` = (17, 23, 19, 27).

**Protocol** (fixed before the sweep ran; `select_dev.py`):

* dev score = unweighted mean end-to-end accuracy over the 9 dev sets (literal, words, heldout_num, wk_a, wk_b,
  ref_a, ref_b, comp_a, comp_b).
* channels: each arm (newdim, newdim_lora, quiet_lora, random_lora) retrained at R in {4, 8, 12} and, for the LoRA
  arms, beta (KL weight) in {0.3, 1, 3}; end to end at every L in {4, 8, 12} with L >= R and each write (4-slot,
  fillmix, fillmix_sym). Per (model, arm, beta), the (R, L, write) with the best dev score; ties go to smaller R, then
  smaller L, then the simpler write. Headline beta per arm: the best dev score with text KL <= 0.05.
* frozen port (step 2 / 2b): per probe (base, ref), the (R, L) cell of the T+L grid with the best dev score.
* the test split is scored once, only for the selected configurations (`run_channel.py --split test` refuses to
  run without `--load`).

## Step 3a / 3b: CPU step and halt loop (2026-12-09)

`cpu.py`: one instruction per call, compiled with `micromachines/hdl` (853 units, 4648 nonzero weights, 8 ReLU layers
per step). State: one-hot PC over 16 slots, HALT flag, step counter, 4 registers of 5 decimal digits (integer wires),
and the program as a ROM section of the state (576 wires: op one-hot, r / s one-hot, 5 immediate digits, jump target
one-hot per slot), so one set of weights runs any program. ISA: SET, MOV, ADD (mod 10^5), SUB (saturating at 0),
DEC, JZ, JMP, HALT; no MUL, so `(a*b)+c` is an ADD / DEC loop. Loops: `run_var` (data-dependent, logs steps per item)
and `run_fixed` (always BUDGET masked iterations, for CUDA-graph capture); timeout -> G = 0 (silent).

`tests/test_cpu.py` (job 6377043, CPU and CUDA, seeds 0 and 1): compiled step vs a pure-Python interpreter on random
programs (every ROM field random, random start PC including past the end, halted starts): **0 state mismatches** over
320,000 compared steps; task programs (500 random inputs per family): 0 wrong; fixed and variable loops give identical
final states at budgets 40 and 300; a timeout gives G = 0 and an all-zero output.

Step counts (min / median / max over 500 inputs): mul_add (a 11-29, b 3-9) 14 / 26 / 38; sum(1..n)+c (n 1-30)
6 / 62 / 122; gcd(a,b)+c (a, b 1-99, by subtraction) 8 / ~78 / ~700; fib(n)+c (n 0-24) 3 / 45 / 87.
Open for 3c: results reach 5 digits (fib(24)+99 = 46467) but the writer bank writes 3, so either widen the writer or
cap the task ranges; registers are integer digits, so the writer needs a one-hot (eq-gate) layer in front.

### Step 2e results (dev sweep: 62 runs; test: the 22 dev-selected configurations, scored once; `results/sweep.md`)

Score = mean end-to-end accuracy over the 9 sets. Headline beta per arm (best dev score with text KL <= 0.05):

| model | arm | beta | R / L | text KL | dev | test |
|---|---|---|---|---|---|---|
| 0.6B | frozen port, base probe (step 2) | - | 8 / 8 | 0 | 30.1 | 33.0 |
| 0.6B | newdim (host frozen) | - | 12 / 12 | 0 | 30.6 | 36.1 |
| 0.6B | newdim_lora | none meets KL <= 0.05 (best: 0.3, R8, KL 0.055) | 8 / 8 | 0.055 | 53.5 | 51.5 |
| 0.6B | quiet_lora | 0.3 | 12 / 12 | 0.030 | 49.2 | 44.9 |
| 0.6B | random_lora | 0.3 | 8 / 8 | 0.025 | 43.7 | 43.8 |
| 1.7B | frozen port, base probe (step 2) | - | 4 / 8 | 0 | 32.4 | 29.0 |
| 1.7B | newdim (host frozen) | - | 8 / 8 | 0 | 28.9 | 34.7 |
| 1.7B | newdim_lora | 0.3 | 4 / 4 | 0.013 | 47.6 | 46.3 |
| 1.7B | quiet_lora | 0.3 | 8 / 8 | 0.009 | 46.5 | 46.3 |
| 1.7B | random_lora | 0.3 | 8 / 8 | 0.010 | 43.2 | 45.7 |

* Aggregate test scores are within -4 / +6 points of dev: the dev-side choices did not inflate the overall numbers.
* The quiet-vs-random advantage of step 2c mostly does not survive: on test 44.9 vs 43.8 (0.6B) and 46.3 vs 45.7 (1.7B).
* beta = 0.3 wins on dev for every LoRA arm and model. Unexplained: on 1.7B the text KL at beta 0.3 is *lower* than at
  beta 1 and 3 (e.g. quiet_lora 0.009 / 0.021 / 0.042); 0.6B newdim_lora exceeds the KL limit at every beta.
* Per column, stated-earlier **b** operands roughly halve on test (0.6B newdim_lora ref_b 64.3 -> 36.3, comp_b 44.7 ->
  22.0) while **a** operands hold (ref_a 73.3 -> 71.0). The channel is not the cause (ref_b read accuracy is higher on
  test: 69.0 -> 79.3). Cause: Qwen merges `*` with the first letter of two of the four test names (`*I`vy, `*L`iz;
  the dev names Ben, Eva, Leo, Zoe keep a separate `*`), and the token reader's `*`-merged list holds only `*s`, `*n`,
  `*t`, so the circuit sees no operator and stays silent on about half the test b-items. A reader coverage bug that only
  the fresh test pool exposed; not fixed in these numbers.
* World-knowledge a: 0 on dev, 10-35 on test. The test A-facts' values (12, 14, 15, 20, 24, 25) overlap the trained
  values (12, 15, 20, 24, 26) more than the dev ones did, so this is likely a value prior, not fact retrieval.
* The dev `words` set (shipped test triples) has a in {17, 19, 23, 27} on about 21% of items, which no channel now sees in
  training; that is why dev words is 75-81 (test words, with HOLD_ALL excluded, 94-100).
* Disclosure: the first test run built `literal` / `words` test sets of only ~16 items (the sampler excluded every
  training-shot triple, which covers nearly all triples); fixed to exclude only dev triples and held-out numbers
  (300 items) and rerun with the same selected configurations. The first run's files are kept in
  `out/sweep/test_run1_small_literal/`. Test facts were also filtered, before any test scoring, to ones both hosts know.

## Step 3c: token reader -> CPU loop -> variable-width writer, four task families (2026-12-09)

`progreader.py` (compiled reader, CPU loading map, out net, slot net), `cpuimplant.py`, `vwriter.py`, `run_cpu_e2e.py`.
One implant, one few-shot prefix (one shot per family), four formats: `(23*7)`, `(sum 1 to 12)`, `(fib 12)`,
`(gcd 84 36)`. The reader finds the pattern ending at each `)+` and loads the family's program (fixed ROM) and the
operands into the CPU; the loop runs to HALT (budget 1024, timeout = silent); the result (1-5 digits) is written over
the span as ` ( the .. (` + P (or ` (` + P when it fills the span exactly); silent when P does not fit. The program
is selected by the reader, not read from hidden states (that is step 4 / later).

`tests/test_progreader.py` (CPU and CUDA): compiled pipeline vs Python reference on token strings with valid spans,
one-token near misses, noise, `gcd(0, b)` (never halts) and results too long for their span: **0 mismatches** (1320
CPU calls incl. 33 timeouts and 59 too-long results, 6472 slots, every F row and G).

Exact-answer accuracy (%), 300 items per family; L = 8 is the a-priori choice (latent_write's shipped layer), L = 4 and
12 shown as sensitivity, not a selection:

| model | family | CPU steps (min / med / max) | plain | text oracle `(P)+c` | text the write stands for | implant L4 | **L8** | L12 |
|---|---|---|---|---|---|---|---|---|
| 0.6B | mul | 14 / 26 / 38 | 13.0 | 97.7 | 96.0 | 94.0 | **93.7** | 94.3 |
| 0.6B | sum 1..n (n 2-60) | 10 / 130 / 242 | 0.7 | 79.7 | 68.0 | 88.7 | **64.3** | 61.3 |
| 0.6B | fib n (n 2-20) | 10 / 45 / 73 | 0.3 | 82.7 | 86.7 | 89.3 | **81.7** | 59.3 |
| 0.6B | gcd (answer 2-15) | 13 / 40 / 261 | 0.0 | 99.0 | 26.3 | 94.0 | **90.0** | 85.3 |
| 1.7B | mul | 14 / 26 / 38 | 23.3 | 98.3 | 98.3 | 98.7 | **97.7** | 95.7 |
| 1.7B | sum | 10 / 130 / 242 | 1.3 | 96.3 | 94.0 | 93.7 | **93.0** | 64.0 |
| 1.7B | fib | 10 / 45 / 73 | 6.0 | 96.7 | 96.3 | 94.0 | **91.0** | 60.0 |
| 1.7B | gcd | 13 / 40 / 261 | 12.7 | 99.3 | 93.3 | 80.3 | **89.0** | 90.3 |

No timeouts on the task items; prompts without a pattern (free text, near-miss prefixes): logits bit-identical, at
every L. The CPU is exact, so every gap to the text oracle is the writer's (a linear bank per slot over
[length, digits]). Against the hand-off's pass bar (close to the text oracle): met for mul; 3-10 points short for sum,
fib, gcd on 1.7B at L8; on 0.6B the 4-digit sums lose most at L8 / L12 (64 / 61) but not at L4 (89). On 0.6B gcd the
write (90-94) beats the text it stands for (26: the 0.6B host is confused by ` ( the the the (6)+c`).

## Step 4: the universal implant vs every arm, on implied-operand and variable-step tasks (2026-12-09)

`tasks4.py` (items), `port4.py` (implant), `run_step4.py` (harness), `select4.py` (selection rule),
`tests/test_port4.py` (circuit check).

**Tasks.** The four step-3c families (`(23*7)`, `(sum 1 to 12)`, `(fib 12)`, `(gcd 84 36)`, all `+c`, the step-3c
one-shot-per-family prefix), each with five operand sources: `lit` (digits), `words` (`(fib eight)`), `wk` (world
knowledge: `(fib the number of holes on a golf course)`), `ref` (bound to an earlier sentence next to a distractor:
`Eva has 18 marbles and 19 stamps. What is (fib Eva's marbles)+80?`), `comp` (worked out: `Eva had 9 marbles and found
6 more.`). sum / fib have one operand, so their non-literal sets are fully implied; mul / gcd `words` sets write both
operands as words, their wk / ref / comp sets imply one operand and keep the other as digits (mixed). 20 sets; the
facts, names and things of the dev and test sets come from the step-2e dev / test pools (test facts: ones both hosts
know); probes are fitted on the fit pools only. Items whose result has more digits than the span has inner tokens
cannot be written in place and are resampled: this only bites `fib_words` (`(fib twelve)` has 2 inner tokens), which
therefore only has n <= 11.

**Implant** (`port4.py`). The reader now finds spans by shape: the nearest ` (` before each `)+` (up to 16 inner
tokens, no `)+` inside), with the family from the first inner token (`sum 1 to`, `fib`, `gcd`, or a `*`-token inside
for mul; all 60 `*`-merged tokens of the Qwen3 vocabulary are reader symbols, which also removes the step-2e `*I` /
`*L` gap). Per operand, a token flag says whether it is literal at its place. The latent port is one ridge probe per
operand digit (x tens / units, y tens / units) on h_R, snapped to one-hots (argmax, margin >= tau = valid), read
either at `)+` in the same prefill (`single`, R <= L) or at the last prompt token of a first, unmodified prefill
(`two`: read late in pass 1, write early in pass 2; costs a second prefill). A compiled mux per operand (T / L / TL /
TLagree, as step 2) feeds the step-3c pipeline: exact load map, CPU loop (budget 1024, timeout = silent), out net, slot
net over the span (now up to 16 slots), big-M write at L with the variable-width bank (`vwriter.py`, spans 3-16).
`tests/test_port4.py`: compiled reader / mux / CPU / out / slot nets vs a Python reference on token sequences with
every family and operand shape, near misses, over-long spans and noise, random port rows (half copying the literal
values), for all four policies, CPU and CUDA: **0 mismatches** (e.g. TL: 1932 CPU calls incl. 46 timeouts and 295
too-long results, 10871 slots). Sizes: reader 430 units / 6565 nnz, mux 63 / 331, slot net 2016 / 6184, CPU step
853 / 4648 (8 layers per step).

**Arms.** plain host; text oracle `(P)+c`; the text the write stands for (` ( the .. (P)+c`); Python tool written
as text (same 4 shots, each with a `Code:` line such as `fib(11)+30`; the host writes the code line, a whitelisted
evaluator runs it; scored on the tool's value; generated tokens counted); the repo's fixed-function implant
(latent_write `(a*b)+c`, shipped 4-slot bank at L8, its own shipped prefix; applies to mul only); the universal
implant with T / L / TL / TLagree. Controls at the TL pick: corrupt (digit classes permuted), mean (fit set's most
frequent digit), shuffle (another item's port value); abstention curve (tau); the CPU cut at a fixed K steps (K = 8 ..
512, timeout = silent) next to the step histogram. Not run here: RL (optional; to be asked), a plain LoRA fine-tune on
the tasks, and channel-trained hosts (step 2c) on the new families.

**Selection rule (fixed before any step-4 implant result; `select4.py`).** dev score = unweighted mean accuracy over
the 20 dev sets (n = 200 each). T: best L. L / TL / TLagree: best (read mode, R, L) over single (R <= L, R in 4 / 8 /
12) and two (R in 4..24 step 4), L in 4 / 8 / 12; ties: single before two, smaller R, smaller L. Headline: TL; controls
and curves at the TL pick. Test (n = 200 per set, new facts / names / things): scored once at the picks, with the base
arms.

### Step 4 results (dev grid: 150 configurations per host; test: scored once at the dev picks; `results/step4_test.md`, `results/step4_dev.md`)

Dev picks (`results/step4_selection.json`): TL, L and TLagree all read **two-pass at R24** (last prompt token of a
first prefill) and write at **L4** on 0.6B; on 1.7B TL also R24 / L4, L and TLagree R8 / L4; T (no port) at L4.
In the grid, later read blocks help the bound operands (ref) and an early write helps everything; the single-pass read
at `)+` is best for literal / words but reads almost nothing of wk / ref / comp.

Exact-answer accuracy (%), test (dev in parentheses), mean over sets, n = 200 per set:

| host | bucket (sets) | plain | text oracle | text the write stands for | Python tool | fixed-function implant | T | L | **TL** | TLagree |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | literal (4) | 2.1 | 87.8 | 65.4 | 100.0 | 95.5 (mul only) | 92.2 | 64.5 | **92.2** | 63.9 |
| 0.6B | implied (10) | 1.2 | 91.8 | 72.9 | 34.1 | 11.0 (mul only) | 2.6 | 39.4 | **44.4** | 39.4 |
| 0.6B | mixed (6) | 1.5 | 91.9 | 50.8 | 21.1 | 2.5 (mul only) | 2.2 | 12.8 | **20.2** | 12.2 |
| 0.6B | all 20 | 1.5 (1.5) | 91.0 (91.9) | 64.8 (66.0) | 43.4 (49.5) | - | 20.4 (20.3) | 36.4 (37.3) | **46.7 (48.2)** | 36.1 (36.8) |
| 1.7B | literal (4) | 11.6 | 96.1 | 92.6 | 100.0 | 95.5 (mul only) | 95.9 | 92.1 | **95.9** | 92.5 |
| 1.7B | implied (10) | 3.2 | 94.8 | 86.4 | 42.6 | 19.5 (mul only) | 4.5 | 42.4 | **44.4** | 42.4 |
| 1.7B | mixed (6) | 4.6 | 90.2 | 63.8 | 27.3 | 3.0 (mul only) | 3.6 | 6.6 | **26.8** | 7.4 |
| 1.7B | all 20 | 5.3 (5.1) | 93.7 (93.3) | 80.9 (79.8) | 49.5 (50.0) | - | 22.5 (21.6) | 41.6 (42.2) | **49.4 (48.4)** | 41.9 (42.1) |

Paired bootstraps over the 4000 test items (10k resamples), TL minus arm: vs plain +45.2 [+43.7, +46.8] (0.6B) /
+44.1 [+42.5, +45.7] (1.7B); vs Python tool **+3.4 [+1.8, +4.9]** / **-0.1 [-1.7, +1.4]**; vs the text oracle -44.3 /
-44.3. On dev, TL vs tool was -1.3 [-2.9, +0.4] / -1.7 [-3.2, -0.1]. So overall **the universal implant ties the
Python tool** and beats the plain host by ~45 points; the token-only implant (T, = step 3c) gains only on literal sets.

**The implant and the tool fail on different items.** Tool: 100% on literal sets and on number words when the host
converts them in text (sum / fib / gcd words 93-100; mul words only 6.5 on 0.6B, 84 on 1.7B, where the host writes
`twenty_nine*four`); on wk / ref / comp the host mostly pastes the phrase into the code (`fib(Eva's marbles)`; 48-51% of
code lines do not run), except gcd, where it often resolves one operand (gcd ref 68). TL: 92-96 on literal (the writer
gap of step 3c), 90-99 on words for mul / sum / fib, and ahead on bound and recalled operands for mul / sum / fib
(1.7B mul_ref 77.5 vs 2.0; sum_ref 30 vs 0; fib_ref 32 vs 3; 0.6B mul_ref 43 vs 3.5).

**The read is the bottleneck, not the loop or the write.** Loaded-value accuracy at the TL pick (test, 1.7B):
literal 100, words 95-99 (gcd words 31.5: two 2-digit numbers from one hidden state), wk 14.5-29, ref 5.5-82,
comp 3-14.5; the CPU result is then exact. The host follows the write: when the loaded value is wrong, the answer
equals the wrong P + c in 72-100% of those items for mul / sum / fib and gcd words (gcd wk / ref / comp 29-72: small results like 4 or 6 compete with
the host's prior). Probe value accuracy rises with R for bound operands (two-pass ref: R4 6.8 -> R24 38.9 on 1.7B),
not for computed ones (comp <= 10 at every R): the frozen hosts do not form "15 - 3 = 12" as a linearly readable
value before answering.

**Controls (test, at the TL pick).** The port's value carries the implied results: corrupted digits 21.3 / 21.4
(implied bucket 2.4 / 1.9, from 44.4), the fit set's mode digits 22.9 / 23.8, another item's value 24.1 / 25.0;
literal sets stay at 92.2 / 95.9 (tokens win the mux). Abstention (tau 0.05-0.5) lowers fire from 100 to 28-79% and
accuracy with it (46.7 -> 28.5 on 0.6B): a silent implant leaves the host alone, which is ~0-5% on these tasks. Silence
on prompts without a span stays as step 3c (the reader only adds the `)+`-inside rule; bit-identical check not rerun).

**Variable looping carries the result.** The same CPU cut at K steps (timeout = silent), mean over the 20 test sets:
K = 8: 1.5 / 5.1, 16: 3.2 / 6.6, 32: 18.9 / 20.2, 64: 36.1 / 38.2, 128: 41.9 / 44.4, **256 and up: 46.7 / 49.4**
(= the unbounded run). Steps used (min / median / max per family, literal test items): mul 18 / 30 / 38, sum
10 / 126 / 242, fib 10 / 38 / 73, gcd 13 / 41.5 / 325; misread gcd operands of 0 never halt and hit the 1024 budget
(silent).

**Cost.** Two-pass TL: one extra prefill per prompt (the first pass is the unmodified host up to block R), the CPU
loop (median 30-126 steps of an 8-layer, 853-unit ReLU net, on the query span only), no extra tokens. Python tool:
~10 generated tokens of code per item, then the evaluator. Within one job (same node): TL 0.0150 vs T 0.0097 s / item
(0.6B), 0.0137 vs 0.0095 (1.7B); tool vs plain 0.087 vs 0.028 (0.6B, includes warm-up) and 0.0168 vs 0.0064 (1.7B).
Wall clock across jobs is not comparable (different nodes, warm-up).

**Caveats.** fib_words only has n <= 11 (results must fit the span). Numbers are shared between fit / dev / test (only
facts, names and things are split). The tool arm gets the same literal-only shots as every arm; shots showing how to
resolve an implied operand in code would likely raise it. 1.7B L and TLagree were picked at R8, TL at R24 (the rule
picks per policy). Not run: channel-trained hosts (step 2c) on these families, a LoRA fine-tune on the tasks, RL.
