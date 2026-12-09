"""Step 3c: token reader -> looping CPU -> variable-width latent writer, for four task families in one implant.

Task formats (inside `What is (...)+c?`; Qwen3 tokens in brackets; m = tokens strictly inside the parentheses):
  mul  (23*7)          [ (][2][3][*][7][)+]                      a*b         m = 4
  sum  (sum 1 to 12)   [ (][sum][ ][1][ to][ ][1][2][)+]         1+...+n     m = 6 / 7
  fib  (fib 12)        [ (][fib][ ][1][2][)+]                    F(n)        m = 3 / 4
  gcd  (gcd 84 36)     [ (][gcd][ ][8][4][ ][3][6][)+]           gcd(a, b)   m = 4..6
The implant computes P (the bracket's value) with the CPU; the host adds c, as in latent_write.

Per forward call (prefill):
  1. reader (compiled, hdl), at every position p: is p a `)+` closing one of the patterns above (nearest ` (` at
     p - m - 1, no ` (` in between)? -> trig, family one-hot, operand digits x (units, tens), y (units, tens), m one-hot.
  2. load (fixed affine map, exact): CPU state = ROM of the family's program + x in r0, y in r1 (+ the constant 1 in r2
     for fib), PC = 0. Programs are cpu.prog_* (operands preloaded, c = 0).
  3. loop: cpu.CPU.run_var, only at triggered positions, until HALT or the step budget (timeout -> silent).
  4. out net (compiled): result digits from the family's output register (r2 / r1 / r2 / r3), its length k (1..5),
     right-aligned digit one-hots; ok = halted.
  5. slot net (compiled), at every position s: slot i = cp - s for the `)+` at cp, i = 1..m (the span's inner tokens).
     Features per slot block: [g_i, g_i * onehot(k), g_i * [q < k] * onehot(digit q)], q = 0..4 from the right.
  6. write entering block L: h' = (h - gate(h, G)) + F @ Wbank_L (big-M gate, as latent_write).
The written text is, read as tokens: ` (` + P when m = k; ` ( the .. the (` + P when m > k (the original ` (`
stays; slot k+1 gets a new ` (` and slots k+2..m get the filler ` the`, as the step-2d fill write); silent when m < k
(P does not fit) and on a timeout.
Disclosures: as latent_write, the write at slot positions uses the value computed at `)+`, which lies up to m tokens
ahead in the prefilled prompt (non-causal lookahead within the prompt). The writer bank is fitted (ridge, vwriter.py);
the reader, the CPU step, the out net and the slot net are compiled; loading the CPU and the loop are fixed torch ops.
"""
import os, sys, random
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from micromachines.hdl import Net, Lin, lsum, compile_net
import cpu as cpumod

FAMS = ["mul", "sum", "fib", "gcd"]
OUTREG = {"mul": 2, "sum": 1, "fib": 3, "gcd": 2}
PROGS = {"mul": cpumod.prog_mul_add(0, 0, 0)[0], "sum": cpumod.prog_sum(0, 0)[0],
         "fib": cpumod.prog_fib(0, 0)[0], "gcd": cpumod.prog_gcd(0, 0, 0)[0]}
CONST_REGS = {"mul": [0, 0, 0, 0], "sum": [0, 0, 0, 0], "fib": [0, 0, 1, 0], "gcd": [0, 0, 0, 0]}
MMAX = 7                    # longest span (sum 1 to nn)
KP = MMAX + 1               # reader window: offsets -KP..0
NSLOT = MMAX                # slots written: 1..m before `)+`
ND = 5                      # result digits
FB = 1 + ND + 10 * ND       # feature block per slot: [g, onehot(len), digit one-hots]


class ReaderSpec:
    TEXT = {**{str(d): [str(d)] for d in range(10)}, "OP": [" ("], "CP": [")+"], "TI": ["*"],
            "SUM": ["sum"], "FIB": ["fib"], "GCD": ["gcd"], "SP": [" "], "TO": [" to"]}
    SYMS = list(TEXT); SI = {s: i for i, s in enumerate(SYMS)}; NS = len(SYMS)


# patterns: (family, elements over offsets -m..-1, x digit offsets (tens, units), y digit offsets (tens, units))
# element: "D" = any digit, or a symbol name; digit offsets index into the elements (None = absent)
def patterns():
    P = [("mul", ["D", "D", "TI", "D"], (0, 1), (None, 3)),
         ("fib", ["FIB", "SP", "D"], (None, 2), (None, None)),
         ("fib", ["FIB", "SP", "D", "D"], (2, 3), (None, None)),
         ("sum", ["SUM", "SP", "1", "TO", "SP", "D"], (None, 5), (None, None)),
         ("sum", ["SUM", "SP", "1", "TO", "SP", "D", "D"], (5, 6), (None, None))]
    for lx in (1, 2):
        for ly in (1, 2):
            el = ["GCD", "SP"] + ["D"] * lx + ["SP"] + ["D"] * ly
            xo = (2, 3) if lx == 2 else (None, 2); y0 = 3 + lx
            yo = (y0, y0 + 1) if ly == 2 else (None, y0)
            P.append(("gcd", el, xo, yo))
    return P


PATTERNS = patterns()
RD_OUT = 1 + len(FAMS) + 4 + MMAX          # trig, fam one-hot, x1, x10, y1, y10, m one-hot (m = 1..MMAX)


def build_reader():
    """Window of symbol flags at offsets -KP..0 -> [trig, fam(4), x_units, x_tens, y_units, y_tens, m_onehot(MMAX)]."""
    sp = ReaderSpec; NS = sp.NS
    net = Net((KP + 1) * NS); A = net.AND
    s = lambda o, ch: net.inp((o + KP) * NS + sp.SI[ch])
    D = lambda o: lsum(s(o, str(d)) for d in range(10))
    V = lambda o: lsum(d * s(o, str(d)) for d in range(1, 10))           # digit value 0..9 (integer wire)
    OR = lambda xs: net.clip01(lsum(xs))
    trig, fam, xu, xt, yu, yt = Lin(), {f: Lin() for f in FAMS}, Lin(), Lin(), Lin(), Lin()
    mo = {m: Lin() for m in range(1, MMAX + 1)}
    for f, el, xo, yo in PATTERNS:
        m = len(el); k = m + 1
        flags = [s(0, "CP"), s(-k, "OP")] + [1 - OR(s(-j, "OP") for j in range(1, k))]
        for j, e in enumerate(el):
            o = -m + j
            flags.append(D(o) if e == "D" else s(o, e))
        g = A(*flags)
        trig = trig + g; fam[f] = fam[f] + g; mo[m] = mo[m] + g
        for (tens, units), (wt, wu) in ((xo, (0, 1)), (yo, (2, 3))):
            if units is not None:
                v = net.sel(V(-m + units), g)
                if wu == 1: xu = xu + v
                else: yu = yu + v
            if tens is not None:
                v = net.sel(V(-m + tens), g)
                if wt == 0: xt = xt + v
                else: yt = yt + v
    outs = [trig] + [fam[f] for f in FAMS] + [xu, xt, yu, yt] + [mo[m] for m in range(1, MMAX + 1)]
    return compile_net(net, outs)


def rd_out(mmax=MMAX): return 1 + len(FAMS) + 4 + mmax


def load_map(sp, mmax=MMAX):
    """Exact affine map reader-out -> CPU state:  state = rd @ M + c0  (rows of rd: rd_out(mmax); the m one-hot rows
    load nothing)."""
    M = torch.zeros(rd_out(mmax), sp.size); c0 = torch.zeros(sp.size)
    c0[sp.pc(0)] = 1.0
    for fi, f in enumerate(FAMS):
        M[1 + fi] = torch.tensor(cpumod.encode(sp, PROGS[f], CONST_REGS[f], pc=sp.N))   # ROM + constants, pc all-zero
    M[1 + len(FAMS) + 0, sp.reg(0, 0)] = 1; M[1 + len(FAMS) + 1, sp.reg(0, 1)] = 1     # x -> r0
    M[1 + len(FAMS) + 2, sp.reg(1, 0)] = 1; M[1 + len(FAMS) + 3, sp.reg(1, 1)] = 1     # y -> r1
    return M, c0


def build_out(sp):
    """[fam(4), halt, regs (NR * ND)] -> [ok, onehot(len) (ND), digit one-hots (q = 0..ND-1 from the right, masked q < len)]."""
    NR = sp.NR
    net = Net(len(FAMS) + 1 + NR * sp.ND); A = net.AND
    fam = [net.inp(i) for i in range(len(FAMS))]; halt = net.inp(len(FAMS))
    reg = lambda q, d: net.inp(len(FAMS) + 1 + q * sp.ND + d)
    OR = lambda xs: net.clip01(lsum(xs))
    ok = halt
    r = [lsum(net.sel(reg(OUTREG[f], d), fam[i], halt) for i, f in enumerate(FAMS)) for d in range(ND)]
    nz = [net.ge(r[d], 1) for d in range(ND)]
    lge = [ok] + [A(ok, OR(nz[d] for d in range(j, ND))) for j in range(1, ND)]          # [len >= j+1]
    outs = [ok] + [lge[j] - (lge[j + 1] if j + 1 < ND else 0) for j in range(ND)]
    for q in range(ND):
        for d in range(10): outs.append(A(lge[q], net.eq(r[q], d)))
    return compile_net(net, outs)


CPF = 1 + ND + 10 * ND        # per-cp features from the out net
SLOT_IN = CPF + MMAX          # + m one-hot from the reader


def build_slot(mmax=MMAX):
    """Lookahead window (offsets 1..mmax) of per-position [cp features (CPF), m one-hot (mmax)] ->
    F = mmax blocks of FB (block i-1 for slot i), then G. (mmax = MMAX: the step-3c net; step 4 uses longer spans.)"""
    sin = CPF + mmax
    net = Net(mmax * sin); A = net.AND
    x = lambda i, j: net.inp((i - 1) * sin + j)
    outs, G = [], Lin()
    for i in range(1, mmax + 1):
        mge = lsum(x(i, CPF + m - 1) for m in range(i, mmax + 1))                         # [m >= i]
        fits = lsum(A(x(i, 1 + k - 1), x(i, CPF + m - 1)) for m in range(1, mmax + 1)
                    for k in range(1, min(m, ND) + 1))                                    # [len(P) <= m]
        g = A(x(i, 0), mge, fits); G = G + g
        outs.append(g)
        outs += [A(g, x(i, 1 + k)) for k in range(ND)]
        outs += [A(g, x(i, 1 + ND + j)) for j in range(10 * ND)]
    return compile_net(net, outs + [G])


# ------------------------------------------------------------------ Python reference (CHECK ONLY)
def ref_parse(toks):
    """toks: token strings of one prompt -> {cp: (family, x, y, m)} for every `)+` closing a pattern."""
    T = ReaderSpec.TEXT; out = {}
    isd = lambda t: len(t) == 1 and t.isdigit()
    def is_(t, e): return isd(t) if e == "D" else t in T[e]
    for cp, t in enumerate(toks):
        if t not in T["CP"]: continue
        for f, el, xo, yo in PATTERNS:
            m = len(el); k = m + 1
            if cp - k < 0 or toks[cp - k] not in T["OP"] or any(toks[cp - j] in T["OP"] for j in range(1, k)): continue
            inner = toks[cp - m:cp]
            if not all(is_(u, e) for u, e in zip(inner, el)): continue
            num = lambda o: (int(inner[o[0]]) * 10 if o[0] is not None else 0) + (int(inner[o[1]]) if o[1] is not None else 0)
            out[cp] = (f, num(xo), num(yo), m)
    return out


def ref_value(f, x, y, budget):
    """-> (P or None on timeout, steps), by the reference interpreter."""
    sp = cpumod.CPUSpec()
    regs = list(CONST_REGS[f]); regs[0] += x; regs[1] += y
    pc, halt, steps, R = cpumod.ref_run(sp, PROGS[f], regs, budget)
    return (R[OUTREG[f]] if halt else None), steps


def ref_slots(toks, budget):
    """{slot position: (i, P)} the implant must write, and {cp: (family, P, steps)}."""
    slots, calls = {}, {}
    for cp, (f, x, y, m) in ref_parse(toks).items():
        P, st = ref_value(f, x, y, budget); calls[cp] = (f, P, st)
        if P is None or len(str(P)) > m: continue                     # timeout, or P does not fit in the span: silent
        for i in range(1, m + 1): slots[cp - i] = (i, P)
    return slots, calls


def slot_text(P, m, i, filler=" the"):
    """What slot i (1 = just before `)+`) reads as in the oracle text for value P in a span of m inner tokens."""
    s = str(P); k = len(s)
    if i <= k: return s[k - i]
    if i == k + 1: return " ("
    return filler


def oracle_inner(P, m, filler=" the"):
    """The text the write stands for: the span's inner tokens (after the original ` (`)."""
    s = str(P); k = len(s)
    if m == k: return s
    return filler * (m - k - 1) + " (" + s


def features(P, i):
    """Feature block FB for slot i of value P (g = 1): [1, onehot(len), masked digit one-hots]."""
    v = [0.0] * FB; s = str(P)[::-1]; v[0] = 1.0; v[len(s)] = 1.0
    for q, ch in enumerate(s): v[1 + ND + 10 * q + int(ch)] = 1.0
    return v


# ------------------------------------------------------------------ tasks (one few-shot prefix for every family)
PREFIX = ("Q: What is (17*6)+41?\nA: 143\n\nQ: What is (sum 1 to 9)+22?\nA: 67\n\n"
          "Q: What is (fib 11)+30?\nA: 119\n\nQ: What is (gcd 48 18)+15?\nA: 21\n\n")


def inner_text(f, x, y):
    return {"mul": f"{x}*{y}", "sum": f"sum 1 to {x}", "fib": f"fib {x}", "gcd": f"gcd {x} {y}"}[f]


def true_value(f, x, y):
    import math
    return {"mul": lambda: x * y, "sum": lambda: x * (x + 1) // 2, "fib": lambda: cpumod.fib(x),
            "gcd": lambda: math.gcd(x, y)}[f]()


def cpu_items(f, n, seed=0):
    """(x, y, c, query, P) for family f. Ranges: mul a 11-29, b 3-9; sum n 2-60; fib n 2-20; gcd a = g*u, b = g*v
    (g 2-15, u, v coprime, a != b, both <= 99: the answer is g, not mostly 1). c 10-99. Shot items excluded."""
    import math
    r = random.Random(seed * 101 + FAMS.index(f)); out = []
    shots = {("mul", 17, 6), ("sum", 9, 0), ("fib", 11, 0), ("gcd", 48, 18)}
    while len(out) < n:
        if f == "mul": x, y = r.randint(11, 29), r.randint(3, 9)
        elif f == "sum": x, y = r.randint(2, 60), 0
        elif f == "fib": x, y = r.randint(2, 20), 0
        else:
            g = r.randint(2, 15); u, v = r.randint(1, 99 // g), r.randint(1, 99 // g)
            if math.gcd(u, v) != 1 or u == v: continue
            x, y = g * u, g * v
        if (f, x, y) in shots: continue
        c = r.randint(10, 99)
        out.append((x, y, c, f"What is ({inner_text(f, x, y)})+{c}?", true_value(f, x, y)))
    return out
