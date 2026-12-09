# Step 5: the latent CPU port — normative spec (v2, 2026-12-09)

The model emits `<tool_call>` (id 151657; v1 used the reserved `<|box_start|>`). On that decode step learned read heads
on the host's layer-R hidden states choose a **slot program** (K instructions) and **data words** (M), all in parallel;
the frozen CPU runs one fixed interpreter (`loopcpu/progs/slotvm.py`, the same for every task) on them; the result is
written back into the residual stream at layer L of the next position, a `</tool_call>` (id 151658) the engine forces.
Two write-back variants share this pipeline: (b) the model then writes `<tool_response>RESP</tool_response>` itself
(ordinary generated tokens, ordinary SFT loss; RESP is the result as text, an entity's name for a position), then
continues; (a) latent-only: no response span, the result exists only as the residual write. Several calls per answer; the CPU's
memory and the earlier calls' results persist within one answer. The plain-Python reference of the semantics is
`loopcpu/port5/vm_ref.py`; the CPU program must equal it.

## Sizes
K = 8 slots, M = 8 data words, MEMN = 16 memory words, at most NCALL = 8 calls per answer, BUDGET = 256 slot executions
per call (more -> ERR).

## Words
A data word with |v| >= 10^18 is read as ERR. An operand code >= 44 reads ERR. A word is `(v, pos)`: `v` a signed fixed-point number with 6 decimals, |v| < 10^18 (in vm_ref: a Python int = value *
10^6); `pos` a context position or -1. Booleans are 0 / 1. `ERR` is a distinct word (any op with an ERR operand -> ERR, except that the unused b of NOT / LD / OUT is ignored).
Overflow (|v| >= 10^18) -> ERR.

## Data words D0..D7 (read heads: pointer + type, + value digits for LATENT)
| type | v | pos |
|---|---|---|
| NONE | 0 | -1 |
| COPY | the number written in the text ending at the end of the pointer token: regex `(\d{1,3}(,\d{3})+\|\d+)?(\.\d+)?$` (commas ignored); no sign (programs negate with SUB) | pointer |
| LATENT | read by digit heads at the pointer: sign, 9 integer digits, 3 decimals | pointer |
| ENTITY | crc32 of the pointer token's text (leading space removed, lowercased) mod 10^9 | pointer |
COPY is only allowed when the pointer is the last token of a digit run (else ERR). The data words of a call are
ordered by text position (D0 is the earliest number in the text that the call reads). SFT programs read only values
anchored in the text (literal digits or number words); values the model would have to compute or know (intermediate
results, world constants) are never read; intermediate results are measured with a detached probe instead. Latent-only ablation: COPY is
disabled and every number is LATENT.

## Operand sources (44)
`D0..D7` data words, `S0..S7` results of this call's slots (only earlier slots in program order are valid targets in
SFT programs; a slot not yet executed reads 0), `R0..R7` results of this answer's calls 0..7 (not yet made -> 0),
`C` constants `0..15, 24, 60, 100, 1000` (20).

## Ops (21); a slot is (op, a, b); b ignored by unary ops
| id | op | result |
|---|---|---|
| 0 | NOP | (no effect) |
| 1 | ADD | a + b |
| 2 | SUB | a - b |
| 3 | MUL | a * b (truncated toward 0 to 6 decimals) |
| 4 | DIV | a / b truncated toward 0 to 6 decimals; b = 0 -> ERR |
| 5 | MOD | a - b * trunc(a / b) (exact); b = 0 -> ERR |
| 6 | MIN | the smaller word (keeps its pos) |
| 7 | MAX | the larger word (keeps its pos) |
| 8 | EQ | 1 if a.v == b.v else 0 |
| 9 | LT | 1 if a.v < b.v else 0 |
| 10 | AND | 1 if a != 0 and b != 0 else 0 |
| 11 | OR | 1 if a != 0 or b != 0 else 0 |
| 12 | NOT | 1 if a == 0 else 0 |
| 13 | LD | MEM[a] (a an integer 0..15 else ERR) |
| 14 | ST | MEM[a] = b; result b |
| 15 | SWAP | swap MEM[a], MEM[b]; result MEM[a] (after) |
| 16 | FIND | first i in [b, 15] with MEM[i].v == a.v (b integer 0..15); none -> 16 |
| 17 | SUMR | sum of MEM[a .. b-1] (integers, 0 <= a <= b <= 16) |
| 18 | SORT | sort MEM[a .. b-1] ascending by v (stable); result 0 |
| 19 | JNZ | if a != 0: next slot = b (b must be an integer 0..7) ; result a |
| 20 | OUT | the call's result := a; result a |
Execution: pc = 0; run slot pc; pc += 1 (or the JNZ target); stop after slot 7. The call result is the last OUT's
word; no OUT -> 0 (a memory-only call). Any ERR result stops the call with result ERR. Arithmetic / comparison results have pos = -1. The call result is stored as R[call index].

## Write-back
A result with pos >= 0 is written as a *position* (learned projection of that position's layer-L state); otherwise as
a *number* (learned vectors for sign, integer length, digit at each place, number of decimals); ERR as one learned
vector. Added to the residual at layer L of the forced `</tool_call>` right after the trigger.

## Not provided (by design)
No task-specific routine (no permutation search, no interval arithmetic, no date logic). Families that cannot be
written with these ops within K, M, NCALL are reported as not covered by the port.
