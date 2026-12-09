"""Step 3c circuit check: compiled reader -> CPU loop -> out net -> slot net vs the Python reference, on token strings.

python tests/test_progreader.py [N=600] [SEED=0]   (torch; CPU and, if present, CUDA)
Sequences mix valid spans of every family (random operands, incl. gcd with a 0 operand, which never halts), corrupted
near misses (one token swapped), and random symbol noise. Compared exactly: every CPU call (position, family, value or
timeout, steps), every slot feature block, and G at every position.
"""
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loopcpu")); sys.path.insert(0, ROOT)
import torch
import progreader as pr
from cpuimplant import Core

N = int(os.environ.get("N", 600)); SEED = int(os.environ.get("SEED", 0)); BUDGET = 1024
TEXT = pr.ReaderSpec.TEXT
NOISE = [t for ts in TEXT.values() for t in ts] + ["x", " the", " of", "("]
DIG = [str(d) for d in range(10)]


def num(r, lo, hi):
    return list(str(r.randint(lo, hi)))


def span(r):
    f = r.choice(pr.FAMS)
    if f == "mul": inner = num(r, 10, 99) + ["*"] + num(r, 0, 9)
    elif f == "fib": inner = ["fib", " "] + num(r, 0, 24)
    elif f == "sum": inner = ["sum", " ", "1", " to", " "] + num(r, 0, 99)
    else: inner = ["gcd", " "] + (["0"] if r.random() < 0.1 else num(r, 1, 99)) + [" "] + num(r, 1, 99)   # gcd(0, b): never halts
    if r.random() < 0.25:                                    # near miss: swap one token
        j = r.randrange(len(inner)); inner[j] = r.choice(NOISE)
    return [" ("] + inner + [")+"]


def sequence(r):
    out = []
    while len(out) < 60:
        u = r.random()
        if u < 0.5: out += span(r)
        elif u < 0.6: out += [" ("] + [r.choice(NOISE) for _ in range(r.randint(0, 8))] + [")+"]
        else: out += [r.choice(NOISE) for _ in range(r.randint(1, 4))]
    return out[:60]


def sym_of(toks):
    x = torch.zeros(len(toks), pr.ReaderSpec.NS)
    for t, tk in enumerate(toks):
        for s, ts in TEXT.items():
            if tk in ts: x[t, pr.ReaderSpec.SI[s]] = 1
    return x


def check(dev):
    r = random.Random(SEED)
    core = Core(BUDGET, dev)
    seqs = [sequence(r) for _ in range(N)]
    sym = torch.stack([sym_of(s) for s in seqs]).to(dev)
    bad_calls = bad_F = bad_G = n_calls = n_slots = 0; tally = {}
    for i0 in range(0, N, 100):
        core.calls = []
        F, G = core(sym[i0:i0 + 100], sym.new_zeros(min(100, N - i0), pr.KP, pr.ReaderSpec.NS))
        got = {(int(b) + i0, int(p)): (pr.FAMS[int(f)], int(P), int(st)) for b, p, f, P, st in torch.cat(core.calls).tolist()} if core.calls else {}
        want = {}
        for b in range(i0, min(i0 + 100, N)):
            slots, calls = pr.ref_slots(seqs[b], BUDGET)
            for cp, (f, P, st) in calls.items(): want[b, cp] = (f, -1 if P is None else P, st)
            Fw = torch.zeros(len(seqs[b]), pr.NSLOT * pr.FB); Gw = torch.zeros(len(seqs[b]))
            for s, (i, P) in slots.items():
                Fw[s, (i - 1) * pr.FB:i * pr.FB] = torch.tensor(pr.features(P, i)); Gw[s] = 1
            n_slots += len(slots)
            bad_F += int((F[b - i0].cpu() != Fw).any(-1).sum()); bad_G += int((G[b - i0, :, 0].cpu() != Gw).sum())
        n_calls += len(want)
        bad_calls += len(set(got.items()) ^ set(want.items()))
        for (b_, cp), (f, P, st) in want.items():
            m = pr.ref_parse(seqs[b_])[cp][3]
            k = (f, "timeout" if P < 0 else "too long (silent)" if len(str(P)) > m else "written"); tally[k] = tally.get(k, 0) + 1
    print(f"[{dev}] {N} sequences: {n_calls} CPU calls ({sorted(tally.items())}), {n_slots} slots written; "
          f"mismatches: calls {bad_calls}, F rows {bad_F}, G {bad_G}")
    print(f"  reader {core.reader.n_units} units / {core.reader.nnz} nnz; out {core.out.n_units} / {core.out.nnz}; "
          f"slot {core.slot.n_units} / {core.slot.nnz}")
    return bad_calls + bad_F + bad_G == 0 and n_calls > 0


ok = check("cpu")
if torch.cuda.is_available(): ok = check("cuda") and ok
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
