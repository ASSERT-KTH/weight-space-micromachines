"""Step 4 circuit check: compiled reader4 -> mux4 -> CPU loop -> out net -> slot net vs the Python reference.

python tests/test_port4.py [N=400] [SEED=0]   (torch; CPU and, if present, CUDA)
Token sequences mix spans of every family with literal operands, word / phrase operands and `*`-merged tokens, one-token
near misses, spans longer than MMAX4, and noise. Port rows are random one-hots with random valid flags; at half the
spans they copy the literal values (so TLagree sees both agreement and disagreement). For each mux policy, compared
exactly: every CPU call (position, family, x, y, value or timeout, steps, token flags), every slot block and G.
"""
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loopcpu")); sys.path.insert(0, ROOT)
import torch
import progreader as pr
import port4 as P4

N = int(os.environ.get("N", 400)); SEED = int(os.environ.get("SEED", 0)); BUDGET = 1024; TLEN = 80
SP = P4.Spec4(["*s", "*n", "*t", "*L", "*I"])
WORDS = [" twelve", "twenty", "-three", "seven", " the", " number", " of", " days", " in", " a", " week", " Tom", "'s",
         " pens", "ele", "ven", "x", " eighteen", " forty", "-eight"]
NOISE = list(SP.text.values()) + WORDS + ["("]


def digits(r, lo=0, hi=99): return list(str(r.randint(lo, hi)))
def words(r, k=None): return [r.choice(WORDS) for _ in range(k or r.randint(1, 8))]
def opnd(r, lit_p=0.5): return [" "] + digits(r) if r.random() < lit_p else words(r)


def span(r):
    f = r.choice(pr.FAMS)
    if f == "mul":
        a = digits(r, 1, 99) if r.random() < 0.5 else words(r, r.randint(1, 4))
        if r.random() < 0.3: inner = a + [r.choice(SP.tx)] + words(r, r.randint(1, 3))
        else: inner = a + ["*"] + (digits(r, 0, 99) if r.random() < 0.5 else words(r, r.randint(1, 4)))
    elif f == "sum": inner = ["sum", " ", "1", " to"] + opnd(r)
    elif f == "fib": inner = ["fib"] + opnd(r)
    else: inner = ["gcd"] + ([" ", "0"] if r.random() < 0.08 else opnd(r)) + opnd(r)
    if r.random() < 0.2:
        j = r.randrange(len(inner)); inner[j] = r.choice(NOISE)
    return [" ("] + inner + [")+"]


def sequence(r):
    out = []
    while len(out) < TLEN:
        u = r.random()
        if u < 0.55: out += span(r)
        elif u < 0.65: out += [" ("] + [r.choice(NOISE) for _ in range(r.randint(0, 20))] + [")+"]
        else: out += [r.choice(NOISE) for _ in range(r.randint(1, 4))]
    return out[:TLEN]


def lat_rows(r, toks):
    L = torch.zeros(len(toks), P4.NLAT)
    par = P4.ref_parse4(toks, SP.tx)
    for j in range(len(toks)):
        dg = [r.randrange(10) for _ in range(P4.NG)]
        if j in par and r.random() < 0.5:
            e = par[j]
            if e["x"] is not None: dg[0], dg[1] = divmod(e["x"], 10)
            if e["y"] is not None: dg[2], dg[3] = divmod(e["y"], 10)
        for g, d in enumerate(dg): L[j, 10 * g + d] = 1
        for g in range(P4.NG): L[j, 40 + g] = float(r.random() < 0.85)
    return L


def check(dev):
    r = random.Random(SEED)
    seqs = [sequence(r) for _ in range(N)]
    sym = torch.stack([SP.sym_of(s) for s in seqs]).to(dev)
    lat = torch.stack([lat_rows(r, s) for s in seqs]).to(dev)
    ok_all = True
    for pol in P4.POLICIES:
        core = P4.Core4(SP, pol, BUDGET, P4.MMAX4, dev)
        bad_c = bad_F = bad_G = n_calls = n_slots = 0; tally = {}
        for i0 in range(0, N, 100):
            nb = min(100, N - i0)
            core.calls = []
            F, G = core(sym[i0:i0 + nb], sym.new_zeros(nb, P4.KP4, SP.NS), lat=lat[i0:i0 + nb])
            got = set()
            for row in (torch.cat(core.calls).tolist() if core.calls else []):
                b, p, f, x, y, Pv, st, tx_, ty_ = row
                got.add((b + i0, p, pr.FAMS[f], x, y, Pv, st, tx_, ty_))
            want = set()
            for b in range(i0, i0 + nb):
                Fw = torch.zeros(TLEN, P4.MMAX4 * pr.FB); Gw = torch.zeros(TLEN)
                for cp, e in P4.ref_parse4(seqs[b], SP.tx).items():
                    okk, x, y = P4.ref_mux4(e, lat[b, cp].tolist(), pol)
                    if not okk: continue
                    Pv, st = pr.ref_value(e["f"], x, y, BUDGET)
                    want.add((b, cp, e["f"], x, y, -1 if Pv is None else Pv, st, int(e["tokx"]), int(e["toky"])))
                    k = "timeout" if Pv is None else "too long" if len(str(Pv)) > e["m"] else "written"
                    tally[k] = tally.get(k, 0) + 1
                    if Pv is None or len(str(Pv)) > e["m"]: continue
                    for i in range(1, e["m"] + 1):
                        Fw[cp - i, (i - 1) * pr.FB:i * pr.FB] = torch.tensor(pr.features(Pv, i)); Gw[cp - i] = 1
                        n_slots += 1
                bad_F += int((F[b - i0].cpu() != Fw).any(-1).sum()); bad_G += int((G[b - i0, :, 0].cpu() != Gw).sum())
            n_calls += len(want); bad_c += len(got ^ want)
        print(f"[{dev}] {pol:8s} {N} seqs: {n_calls} CPU calls {sorted(tally.items())}, {n_slots} slots; "
              f"mismatches: calls {bad_c}, F rows {bad_F}, G {bad_G}")
        ok_all = ok_all and bad_c + bad_F + bad_G == 0 and n_calls > 0
    print(f"  reader4 {core.reader.n_units} units / {core.reader.nnz} nnz; mux4 ({pol}) {core.mux.n_units} / {core.mux.nnz}; "
          f"slot {core.slot.n_units} / {core.slot.nnz}")
    # literal-operand coverage of the reference itself on the task formats (token flags)
    return ok_all


ok = check("cpu")
if torch.cuda.is_available(): ok = check("cuda") and ok
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
