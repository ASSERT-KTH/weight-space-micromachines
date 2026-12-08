## Qwen3-1.7B-Base: latent port on (a*b)+c mid (n = 300 per bucket, same items)

Read position: `)+` - 1; main config: write L = 8, read R = 2 (R picked by held-out probe accuracy on the fit split); tau = 0 unless stated.

Examples: literal: `What is (23*6)+35?`; implied: `What is (twenty-three*six)+35?`; mixed: `What is (23*six)+35?`

### Accuracy (%) at L = 8, R = 2

| arm | operand source | literal | implied | mixed |
|---|---|---:|---:|---:|
| plain | none (host alone) | 26.3 | 10.3 | 18.3 |
| text oracle `(P)+c` | answer in text | 99.0 | 99.0 | 99.0 |
| T | token reader only (shipped implant) | 97.3 | 11.3 | 15.3 |
| L | latent port only | 97.0 | 97.3 | 97.7 |
| T+L | token if literal, else port | 97.3 | 98.0 | 97.7 |
| T+L-agree | literal operands must agree with port | 97.3 | 98.0 | 97.7 |
| L-mean | mean value code where L fires | 0.0 | 0.0 | 0.0 |
| L, query-only probe | port, probe fitted at the query only | 97.3 | 98.0 | 97.7 |

L-shuf (port digits permuted: a tens 1<->2, a units +3 mod 10, b +2 within 3..9): output = scrambled P' + c in literal 42.3%, implied 44.3%, mixed 44.7%; the port fired (P' has 3 digits) on 50.7%, 50.7%, 50.7%; true answer 13.3%, 5.7%, 6.3%.
Query fire rate / P correct at the query (%): L 100.0/100.0, 100.0/100.0, 100.0/100.0; TL 100.0/100.0, 100.0/100.0, 100.0/100.0; TLagree 100.0/100.0, 100.0/100.0, 100.0/100.0.

### Probe accuracy (all three digits right, %), at the read position

| R | literal query | implied query | mixed query | shots (fixed prefix) | query-only probe: implied query / shots |
|---|---:|---:|---:|---:|---:|
| 0 | 7.0 | 5.0 | 6.3 | 0.0 | 5.7 / 0.0 |
| 2 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 / 50.0 |
| 4 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 / 25.0 |
| 6 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 / 50.0 |
| 8 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 / 50.0 |
| 10 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 / 25.0 |
| 12 | 100.0 | 100.0 | 99.0 | 50.0 | 100.0 / 25.0 |

### Read layer R x write layer L: accuracy (%) of T+L / L on implied items

| L \ R | 0 | 2 | 4 | 6 | 8 | 10 | 12 | T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4.7 / 0.3 | 98.0 / 96.7 | 98.0 / 96.7 |  |  |  |  | 12.3 |
| 8 | 4.7 / 1.7 | 98.0 / 97.3 | 98.0 / 97.3 | 98.0 / 95.0 | 98.0 / 95.0 |  |  | 11.3 |
| 12 | 4.3 / 2.7 | 90.7 / 91.0 | 90.7 / 91.0 | 90.7 / 89.3 | 90.7 / 89.3 | 90.7 / 89.3 | 90.7 / 90.7 | 12.3 |

### Abstention threshold tau (L = 8, R = 2): accuracy / query fire rate (%), and near-miss writes

| tau | L literal | L implied | L mixed | T+L literal | T+L implied | T+L mixed | `(d*ddd)+c` prompts written (L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 97.0 / 100.0 | 97.3 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 26/50 |
| 0.1 | 97.0 / 100.0 | 97.3 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 13/50 |
| 0.2 | 97.0 / 100.0 | 97.3 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 8/50 |
| 0.3 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 6/50 |
| 0.4 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 5/50 |
| 0.5 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 97.3 / 100.0 | 98.0 / 100.0 | 97.7 / 100.0 | 4/50 |

### Accuracy by tokens inside the parentheses (implied bucket, %)

| inner tokens | n | plain | T+L |
|---|---:|---:|---:|
| 3 | 18 | 0.0 | 100.0 |
| 4 | 238 | 12.2 | 97.5 |
| 5 | 44 | 4.5 | 100.0 |

### Checks

* compiled circuit vs Python mux reference: 0 slot mismatches, 0 value mismatches over 30000 reference slots (4 policies x 3 buckets, all spans incl. shots)
* entering block L, positions not written are bit-identical: True (max |h| 12096.0, big-M 1e6)
* silent, T: a*b_no_parens 0/50 written, logits bit-identical 2/2 batches, (a+b)*c 0/50 written, logits bit-identical 2/2 batches, (a*b)*c 0/50 written, logits bit-identical 2/2 batches, (d*ddd)+c 0/50 written, logits bit-identical 2/2 batches, free_text 0/18 written, logits bit-identical 1/1 batches, (P)+c_oracle 0/100 written, logits bit-identical 4/4 batches
* silent, L_tau0.0: a*b_no_parens 0/50 written, logits bit-identical 2/2 batches, (a+b)*c 0/50 written, logits bit-identical 2/2 batches, (a*b)*c 0/50 written, logits bit-identical 2/2 batches, (d*ddd)+c 26/50 written, logits bit-identical 0/2 batches, free_text 0/18 written, logits bit-identical 1/1 batches, (P)+c_oracle 0/100 written, logits bit-identical 4/4 batches
* silent, TL_tau0.0: a*b_no_parens 0/50 written, logits bit-identical 2/2 batches, (a+b)*c 0/50 written, logits bit-identical 2/2 batches, (a*b)*c 0/50 written, logits bit-identical 2/2 batches, (d*ddd)+c 26/50 written, logits bit-identical 0/2 batches, free_text 0/18 written, logits bit-identical 1/1 batches, (P)+c_oracle 0/100 written, logits bit-identical 4/4 batches
* circuit size (units / nnz): T 644/8668, L 524/8308, TL 772/9724, TLagree 896/10088
