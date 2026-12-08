"""Exactness of the latent-port mux circuit (loopcpu/hreader.py), no model needed.

Random token sequences built from `(a*b)+c` spans in every form (digits / words / mixed, `*`-merged tokens, inner
lengths 3..8), near misses (`)*`, 1x3-digit layouts, no `*`) and filler, with random port features (one-hot digits and
valid flags). For every policy and both read offsets, the compiled circuit's fired slots, P, and F rows must equal the
plain-Python mux (hreader.ref_spans).     python tests/test_port_circuit.py [N_SEQ=400] [SEED=0]
"""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loopcpu"))
import torch
from hreader import (PortSpec, build_port_circuit, ref_spans, win_width, kf_of, POLICIES, NL, NSLOT, BLK, NP)
from micromachines.hdl import ReLUNet

N_SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 400
r = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
WORDTOK = ["twenty", "-three", "ele", "ven", "se", "vent", "een", "seven", "ix", "ine", "four", "teen", "wo"]
FILL = ["What", " is", " Q", ":", "\n", "A", " ", "?", "5", "8", ")", "+", " pens", "."]


def operand(two_digit):
    if r.random() < 0.5:
        return list(str(r.randint(11, 29))) if two_digit else [str(r.randint(0, 9))]
    return [r.choice(WORDTOK) for _ in range(r.randint(1, 3) if r.random() < 0.8 else r.randint(4, 12))]   # long phrases too


def span():
    op = [r.choice([" (", "("])]; a = operand(True); b = operand(False)
    star = ["*"]
    if r.random() < 0.2: star = [r.choice(["*s", "*n", "*t"])]; b = b[1:] or [r.choice(WORDTOK)]
    if r.random() < 0.1: star = []                                         # no `*`
    close = [")+"] if r.random() < 0.85 else [r.choice([")", ")*", ")-"])]
    if r.random() < 0.1: a = list(str(r.randint(1, 9))); b = list(str(r.randint(100, 999)))
    return op + a + star + b + close + list(str(r.randint(10, 99)))


def seq():
    t = []
    for _ in range(r.randint(1, 4)):
        t += [r.choice(FILL) for _ in range(r.randint(0, 6))] + span()
    return t + [r.choice(FILL) for _ in range(r.randint(0, 4))]


sp = PortSpec
def window(tstrs, kmax, nslot):
    KP = kmax - 1; T = len(tstrs); sym = torch.zeros(T, sp.NS)
    for j, t in enumerate(tstrs):
        for s_, texts in sp.TEXT.items():
            if t in texts: sym[j, sp.SI[s_]] = 1
    allx = torch.cat([torch.zeros(KP, sp.NS), sym, torch.zeros(kf_of(nslot), sp.NS)])
    W = win_width(kmax, nslot); return allx.unfold(0, W, 1).permute(0, 2, 1).reshape(T, W * sp.NS)


def rand_lat(T):
    x = torch.zeros(T, NL)
    for j in range(T):
        x[j, r.choice([1, 2, 0, 3])] = 1; x[j, 10 + r.randint(0, 9)] = 1; x[j, 20 + r.choice(range(3, 10))] = 1
        for g in range(3): x[j, 30 + g] = float(r.random() < 0.85)
    return x


seqs = [seq() for _ in range(N_SEQ)]
lats = [rand_lat(len(s)) for s in seqs]
fails = 0
for kmax, ro, nslot, fill in ((9, 0, 4, "all"), (9, -1, 4, "all"), (16, 0, 4, "all"), (16, -1, 4, "all"), (16, 0, 15, "all"),
                             (16, -1, 15, "all"), (12, -1, 8, "all"), (16, -1, 15, "sym"), (16, 0, 15, "sym")):
    LOFFS = range(0, nslot + 1)
    for pol in POLICIES:
        net = ReLUNet(build_port_circuit(pol, ro, kmax, nslot, fill)); NF = nslot * BLK
        bad = nfired = 0
        for tstrs, lat in zip(seqs, lats):
            T = len(tstrs)
            lp = torch.cat([lat, torch.zeros(LOFFS[-1], NL)])
            lwin = lp.unfold(0, len(LOFFS), 1).permute(0, 2, 1).reshape(T, len(LOFFS) * NL)
            o = net(torch.cat([window(tstrs, kmax, nslot), lwin], -1)[None])[0]
            F, G, P = o[:, :NF], o[:, NF + 1], o[:, NF]
            ref = ref_spans(tstrs, lat, pol, ro, kmax, nslot, fill); nfired += len(ref)
            fired = set((G > 0.5).nonzero().flatten().tolist())
            bad += len(fired ^ set(ref))
            for s_, (i, Pv, a, b) in ref.items():
                want = torch.zeros(NF); want[(i - 1) * BLK] = 1
                for q, ch in enumerate(str(Pv).zfill(NP)): want[(i - 1) * BLK + 1 + 10 * q + int(ch)] = 1
                bad += int(not torch.equal(F[s_], want) or int(P[s_]) != Pv)
            nz = (o[:, :NF] != o[:, :NF].round()).any() or ((G != 0) & (G != 1)).any()
            bad += int(nz)
        print(f"kmax {kmax:2d} nslot {nslot:2d} fill {fill} policy {pol:8s} read_off {ro:+d}: {N_SEQ} sequences, {nfired} slots fired (reference), {bad} mismatches, "
              f"{net.n_units} units / {net.nnz} nnz")
        fails += bad
print("TOTAL MISMATCHES", fails); print("PASS" if fails == 0 else "FAIL"); sys.exit(int(fails > 0))
