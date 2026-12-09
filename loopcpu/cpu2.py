"""CPU v2: a word machine with RAM, compiled to one fixed ReLU circuit (micromachines/hdl). One call = one instruction.

v1 (cpu.py) had 4 decimal registers and no memory; enough for one loop, not for a parser or multi-word arithmetic.
v2 keeps the v1 contract (the program is DATA in the state vector, the weights never change between programs) and adds
scalar words, a register file, RAM, multiply / divide, compare-and-branch and an indirect jump (for call / return).

State (every wire a non-negative integer < 2^21, so float32 is exact):
  pc            scalar program counter (pc >= N reads an empty slot = HALT)
  halt, steps   0/1 flag; instructions executed (HALT included)
  R[NR]         registers, words 0 .. WMAX-1.  R0 is never written (reads 0); the driver puts the input in R1 and
                reads the output from R2 (see Spec2.IN / OUT)
  MEM[NM]       RAM words
  ROM[N][6]     per slot: op, d, a, b, imm + IMM_OFF, tgt  (all scalars)
The compiled net maps the whole state to the next mutable part (pc, halt, steps, R, MEM); ROM passes through.

ISA.  X = R[a], Y = R[b] + imm, Z = R[d].  Words are unsigned; a program keeps every value in range (the reference
interpreter asserts it, the circuit assumes it).
  HALT                     halt = 1 (op 0; also an empty slot or pc past the end)
  (Y may be negative, e.g. an address offset, as long as the result is in range)
  ADD  d, a, b, imm        R[d] = X + Y
  SUB  d, a, b, imm        R[d] = max(X - Y, 0)
  MUL  d, a, b, imm        R[d] = X * Y          needs Y < QMAX
  DIV  d, a, b, imm        R[d] = X // Y         needs 1 <= Y < DMAX and X // Y < QMAX
  MOD  d, a, b, imm        R[d] = X % Y          same
  LD   d, a, b, imm        R[d] = MEM[X + Y]
  ST   d, a, b, imm        MEM[X + Y] = Z
  JLT / JGE / JEQ / JNE    a, b, imm, tgt: jump to tgt if X < Y / X >= Y / X == Y / X != Y
  JMP  tgt
  JR   a, b, imm           pc = X + Y            (return through a link register)

    python loopcpu/cpu2.py        -> circuit size (needs torch)
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OPS = ["HALT", "ADD", "SUB", "MUL", "DIV", "MOD", "LD", "ST", "JLT", "JGE", "JEQ", "JNE", "JMP", "JR"]
OP = {o: i for i, o in enumerate(OPS)}
WRITES = ["ADD", "SUB", "MUL", "DIV", "MOD", "LD"]
JUMPS = ["JLT", "JGE", "JEQ", "JNE", "JMP"]
WMAX = 1 << 20                 # words are 0 .. WMAX-1
QMAX = 1 << 10                 # multiplier / quotient bound
DMAX = 1 << 13                 # divisor bound (keeps every DIV threshold unit exact in float32)
GATE = 1 << 22                 # big-M for gated values: every gated value has |v| <= 2^22, so v - GATE stays exact
IMM_OFF = 1 << 20              # imm is stored as imm + IMM_OFF (non-negative), |imm| < 2^20
FIELDS = ["op", "d", "a", "b", "imm", "tgt"]


class Spec2:
    IN, OUT = 1, 2             # driver: R1 = input word at entry, R2 = output word at HALT

    def __init__(self, N=1024, NR=32, NM=512):
        self.N, self.NR, self.NM = N, NR, NM
        self.PC, self.HALT, self.STEPS = 0, 1, 2
        self.R0 = 3
        self.M0 = self.R0 + NR
        self.MUT = self.M0 + NM                      # mutable part
        self.ROM0 = self.MUT
        self.size = self.MUT + 6 * N

    def reg(self, q): return self.R0 + q
    def mem(self, m): return self.M0 + m
    def rom(self, k, f): return self.ROM0 + 6 * k + FIELDS.index(f)

    def __repr__(self): return f"Spec2(N={self.N}, NR={self.NR}, NM={self.NM})"


# ------------------------------------------------------------------ reference interpreter (plain Python, no torch)
class Machine:
    """Plain-Python reference. rom: list of (op, d, a, b, imm, tgt) tuples (op a string)."""

    def __init__(self, sp, rom, mem=None):
        assert len(rom) <= sp.N, f"program has {len(rom)} slots, ROM holds {sp.N}"
        self.sp, self.rom = sp, rom
        self.R = [0] * sp.NR
        self.M = list(mem) + [0] * (sp.NM - len(mem)) if mem is not None else [0] * sp.NM
        assert len(self.M) == sp.NM
        self.steps_total = 0

    def _w(self, v, what):
        assert 0 <= v < WMAX, f"{what} = {v} out of range"
        return v

    def call(self, x, budget=1 << 30):
        """One token: pc = 0, R1 = x, R2 = 0, run to HALT. -> (R2, steps, halted)."""
        sp, R, M, rom = self.sp, self.R, self.M, self.rom
        R[sp.IN] = self._w(x, "input"); R[sp.OUT] = 0; R[0] = 0
        pc, steps = 0, 0
        while steps < budget:
            steps += 1
            if pc >= len(rom): break
            o, d, a, b, imm, t = rom[pc]
            if o == "HALT": break
            X = R[a]; Y = R[b] + imm; nxt = pc + 1
            if o in WRITES:
                assert d != 0, "R0 is read-only"
                if o == "ADD": v = X + Y
                elif o == "SUB": v = max(X - Y, 0)
                elif o == "MUL":
                    assert 0 <= Y < QMAX, f"MUL multiplier {Y} at pc {pc}"; v = X * Y
                elif o in ("DIV", "MOD"):
                    assert 1 <= Y < DMAX and X // Y < QMAX, f"{o} {X} / {Y} at pc {pc}"
                    v = X // Y if o == "DIV" else X % Y
                else:
                    assert 0 <= X + Y < sp.NM, f"LD address {X + Y} at pc {pc}"; v = M[X + Y]
                R[d] = self._w(v, f"{o} result at pc {pc}")
            elif o == "ST":
                assert 0 <= X + Y < sp.NM, f"ST address {X + Y} at pc {pc}"; M[X + Y] = R[d]
            elif o == "JMP": nxt = t
            elif o == "JR": nxt = X + Y
            else:
                take = {"JLT": X < Y, "JGE": X >= Y, "JEQ": X == Y, "JNE": X != Y}[o]
                if take: nxt = t
            pc = nxt
        else:
            self.steps_total += steps
            return 0, steps, False
        self.steps_total += steps
        return R[sp.OUT], steps, True


# ------------------------------------------------------------------ state encoding (for the circuit)
def encode(sp, rom, R, M, pc=0, halt=0, steps=0):
    x = [0.0] * sp.size
    x[sp.PC], x[sp.HALT], x[sp.STEPS] = float(pc), float(halt), float(steps)
    for q, v in enumerate(R): x[sp.reg(q)] = float(v)
    for m, v in enumerate(M): x[sp.mem(m)] = float(v)
    for k, ins in enumerate(rom):
        o, d, a, b, imm, t = ins
        for f, v in zip(FIELDS, (OP[o], d, a, b, imm + IMM_OFF, t)): x[sp.rom(k, f)] = float(v)
    for k in range(len(rom), sp.N): x[sp.rom(k, "imm")] = float(IMM_OFF)       # empty slots: op 0 = HALT
    return x


def decode(sp, x):
    x = [float(v) for v in x[:sp.MUT]]
    assert all(v == int(v) and v >= 0 for v in x), "non-integer or negative wire"
    return (int(x[sp.PC]), int(x[sp.HALT]), int(x[sp.STEPS]),
            [int(x[sp.reg(q)]) for q in range(sp.NR)], [int(x[sp.mem(m)]) for m in range(sp.NM)])


def ref_step(sp, rom, st):
    """One instruction of the reference, on (pc, halt, steps, R, M) (no precondition asserts: for random tests)."""
    pc, halt, steps, R, M = st
    if halt: return st
    R, M = list(R), list(M)
    o, d, a, b, imm, t = rom[pc] if pc < len(rom) else ("HALT", 0, 0, 0, 0, 0)
    X, Y, nxt = R[a], R[b] + imm, pc + 1
    if o == "HALT": return (pc, 1, steps + 1, R, M)
    if o in WRITES and d != 0:
        R[d] = {"ADD": lambda: X + Y, "SUB": lambda: max(X - Y, 0), "MUL": lambda: X * Y, "DIV": lambda: X // Y,
                "MOD": lambda: X % Y, "LD": lambda: M[X + Y]}[o]()
    elif o == "ST": M[X + Y] = R[d]
    elif o == "JMP": nxt = t
    elif o == "JR": nxt = X + Y
    elif o in ("JLT", "JGE", "JEQ", "JNE"):
        if {"JLT": X < Y, "JGE": X >= Y, "JEQ": X == Y, "JNE": X != Y}[o]: nxt = t
    return (nxt, 0, steps + 1, R, M)


def random_case(sp, r, nprog=None):
    """A random program and state; the instruction at pc is made to meet the ISA preconditions on that state (one
    step is checked, so only that instruction has to be valid). Every field of every slot is filled."""
    nprog = nprog or sp.N
    R = [0] + [r.choice([r.randrange(WMAX), r.randrange(QMAX), r.randrange(sp.NM), r.randrange(20)]) for _ in range(sp.NR - 1)]
    M = [r.choice([r.randrange(WMAX), r.randrange(100)]) for _ in range(sp.NM)]
    rom = [(r.choice(OPS), r.randrange(1, sp.NR), r.randrange(sp.NR), r.randrange(sp.NR), r.randrange(-50, 50), r.randrange(sp.N))
           for _ in range(nprog)]
    pc = r.randrange(sp.N + 3)
    if pc < nprog:
        o, d, a, b, imm, t = rom[pc]
        if b == a and a: b = 0 if r.random() < 0.5 else (a % (sp.NR - 1)) + 1   # X and Y set independently below

        def setX(xv):
            if a: R[a] = xv
            return R[a]

        def setY(yv):                                    # choose imm (or R[b]) so that R[b] + imm == yv
            if abs(yv - R[b]) < (1 << 20): return yv - R[b]
            if b: R[b] = 0
            return yv
        if o == "MUL":
            yv = r.randrange(QMAX); setX(r.randrange(WMAX // max(yv, 1))); imm = setY(yv)
        elif o in ("DIV", "MOD"):
            yv = r.choice([r.randrange(1, 20), r.randrange(1, DMAX)]); setX(r.randrange(min(WMAX, QMAX * yv))); imm = setY(yv)
        elif o in ("LD", "ST", "JR"):
            av = r.randrange(sp.NM if o != "JR" else sp.N + 2)
            X = setX(r.randrange(av + 1)) if r.random() < 0.7 else setX(av + r.randrange(5))
            imm = setY(av - X)
        elif o == "ADD":
            X = setX(r.randrange(WMAX)); imm = setY(r.randrange(-X, WMAX - X))
        elif o == "SUB":
            X = setX(r.randrange(WMAX)); imm = setY(r.randrange(X - WMAX + 1, WMAX))
        elif o in ("JLT", "JGE", "JEQ", "JNE"):
            X = setX(r.randrange(WMAX)); imm = setY(X + r.choice([-1, 0, 1, r.randrange(-1000, 1000)]))
        rom[pc] = (o, d, a, b, imm, t)
    return rom, R, M, pc, int(r.random() < 0.05), r.randrange(1000)


# ------------------------------------------------------------------ the circuit
def build_cpu2(sp):
    """-> compiled net mapping the full state [sp.size] to the next mutable part [sp.MUT]."""
    from micromachines.hdl import Net, Lin, lsum, compile_net
    N, NR, NM = sp.N, sp.NR, sp.NM
    net = Net(sp.size); I, A = net.inp, net.AND
    def sel(v, *flags, M=GATE): return net.sel(v, *flags, M=M)

    # A flag used as a gate is multiplied by the big-M bound inside sel(); a ge() is a difference of two relu wires as
    # large as its argument, so it is first turned into its own 0/1 wire (bit) to keep every pre-activation exact.
    def bit(lin): return net.relu(lin)

    def onehot(v, n):                                    # v integer >= 0 -> [v == k] for k < n, as 0/1 wires
        ge = [Lin(c=1)] + [net.ge(v, k) for k in range(1, n + 1)]
        return [bit(ge[k] - ge[k + 1]) for k in range(n)]

    pc, halt, steps = I(sp.PC), I(sp.HALT), I(sp.STEPS)
    run = 1 - halt
    R = [I(sp.reg(q)) for q in range(NR)]
    Mm = [I(sp.mem(m)) for m in range(NM)]

    # fetch: pc one-hot, then each field is a sum of gated slot values (pc >= N -> all zero -> op 0 = HALT)
    pch = onehot(pc, N)
    lim = {"op": len(OPS), "d": NR, "a": NR, "b": NR, "imm": 2 * IMM_OFF, "tgt": N + 4}
    # each field becomes one wire (relu of a non-negative sum), so later units read 1 wire instead of N
    fld = {f: net.relu(lsum(sel(I(sp.rom(k, f)), pch[k], M=lim[f]) for k in range(N))) for f in FIELDS}
    imm = fld["imm"] - IMM_OFF
    # an empty fetch (pc >= N) gives imm = -IMM_OFF; harmless: op is HALT there

    opv = onehot(fld["op"], len(OPS)); f = {o: opv[i] for i, o in enumerate(OPS)}
    fr = {o: A(run, f[o]) for o in OPS}                  # op AND running: a halted state computes nothing
    dh, ah, bh = onehot(fld["d"], NR), onehot(fld["a"], NR), onehot(fld["b"], NR)
    X = net.relu(lsum(sel(R[q], ah[q]) for q in range(1, NR)))
    Yr = net.relu(lsum(sel(R[q], bh[q]) for q in range(1, NR)))
    Z = net.relu(lsum(sel(R[q], dh[q]) for q in range(1, NR)))
    Y = Yr + imm                                         # may be negative (an offset); |Y| < 2^21

    # ALU. Every value stays within |v| <= 2^22 whatever the op (MUL and DIV / MOD terms are gated by their own op, so
    # their large partial sums never exist on other ops); a result is used only under its op flag at write-back.
    add = X + Y
    sub = net.relu(X - Y)
    mul = lsum(sel(X, bit(net.ge(Y, k)), fr["MUL"]) for k in range(1, QMAX))
    dm = fr["DIV"] + fr["MOD"]
    Yd = net.relu(net.relu(Y) - net.relu(Y - DMAX))     # Y clamped to 0..DMAX (own wire): every X - k*Yd below is exact
    t = [A(net.ge(X - k * Yd, 0), dm) for k in range(1, QMAX)]                  # [X >= k*Y]  (1 <= Y < DMAX on DIV / MOD)
    div = lsum(t)
    mod = X - lsum(sel(Yd, tk, M=DMAX) for tk in t)
    addr = X + Y
    mh = onehot(addr, NM)
    ld = lsum(sel(Mm[m], mh[m]) for m in range(NM))

    # write-back
    g = lambda v, o: sel(v, fr[o])
    res = g(add, "ADD") + g(sub, "SUB") + g(mul, "MUL") + g(div, "DIV") + g(mod, "MOD") + g(ld, "LD")
    wr = lsum(fr[o] for o in WRITES)
    newR = [Lin()] + [R[q] - sel(R[q], wr, dh[q]) + sel(res, wr, dh[q]) for q in range(1, NR)]
    st = fr["ST"]
    newM = [Mm[m] - sel(Mm[m], st, mh[m]) + sel(Z, st, mh[m]) for m in range(NM)]

    # control
    lt = net.ge(Y - X, 1)                                # X < Y
    dif = net.relu(X - Y) + net.relu(Y - X)
    eq = 1 - net.ge(dif, 1)
    take = A(f["JLT"], lt) + A(f["JGE"], 1 - lt) + A(f["JEQ"], eq) + A(f["JNE"], 1 - eq) + f["JMP"]
    jr = f["JR"]
    fh = f["HALT"]
    j_t, j_r = A(run, take), A(run, jr)
    adv = A(run, 1 - take - jr - fh)
    stay = 1 - j_t - j_r - adv
    pc_next = sel(fld["tgt"], j_t) + sel(addr, j_r) + sel(pc + 1, adv) + sel(pc, stay)
    outs = [pc_next, halt + A(run, fh), steps + run] + newR + newM
    return compile_net(net, outs)


def circuit_stats(comp):
    import numpy as np
    layers = comp["layers"]
    return dict(units=comp["n_units"], layers=len(layers),
                nonzeros=int(sum(int((W != 0).sum()) for _, W, _ in layers)),
                widths=[len(b) for _, _, b in layers])


if __name__ == "__main__":
    import time
    for sp in (Spec2(N=64, NR=8, NM=32), Spec2()):
        t0 = time.time(); c = build_cpu2(sp); s = circuit_stats(c)
        print(sp, {k: v for k, v in s.items() if k != "widths"}, "widths", s["widths"], f"{time.time() - t0:.1f}s")
