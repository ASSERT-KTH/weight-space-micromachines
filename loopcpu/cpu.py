"""A compiled one-instruction CPU step (micromachines/hdl) and its halt loop: the universal part of the looping implant.

One set of ReLU weights runs ANY program: the program lives in a ROM section of the state vector, not in the weights.
A call executes one instruction; the loop repeats the call until HALT or a step budget (timeout -> gate G = 0, the
implant stays silent and the host answers alone).

State vector (all wires small integers, so float32 is exact), for N instruction slots, NR registers of ND digits:
  pc      [N]        one-hot program counter; all-zero = fell off the end (treated as HALT)
  halt    [1]        0 / 1; once 1, every later step leaves the whole state unchanged
  steps   [1]        instructions executed so far (HALT included)
  regs    [NR * ND]  register q digit d (LSB first) at N + 2 + q * ND + d, each an integer 0..9
  rom     [N * RS]   per slot: op one-hot [7] (SET MOV ADD SUB DEC JZ JMP; all-zero = HALT), r one-hot [NR],
                     s one-hot [NR], imm digits [ND] (0..9, LSB first), target one-hot [N]
The compiled net maps the state to the next mutable part (pc, halt, steps, regs); the ROM is passed through unchanged.

ISA (registers hold 0 .. 10^ND - 1):
  SET r, imm   r = imm
  MOV r, s     r = s
  ADD r, s     r = (r + s) mod 10^ND           (wraps; no overflow flag)
  SUB r, s     r = max(r - s, 0)               (saturating "monus": SUB + JZ doubles as the compare r <= s)
  DEC r        r = max(r - 1, 0)
  JZ  r, t     pc = t if r == 0 else pc + 1
  JMP t        pc = t
  HALT         halt = 1 (an empty slot is HALT; so is running past the last slot)
No MUL: a product is an ADD / DEC loop (mul_add below), which is also what makes step counts data-dependent.

    python loopcpu/cpu.py      -> circuit size, task programs and their step counts (needs torch)
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from micromachines.hdl import Net, lsum, compile_net

OPS = ["SET", "MOV", "ADD", "SUB", "DEC", "JZ", "JMP"]          # HALT = no op bit set
WRITES = ["SET", "MOV", "ADD", "SUB", "DEC"]                     # ops that write register r


class CPUSpec:
    """Index layout of the state vector."""

    def __init__(self, N=16, NR=4, ND=5):
        self.N, self.NR, self.ND = N, NR, ND
        self.NOP = len(OPS)
        self.HALT, self.STEPS = N, N + 1
        self.MUT = N + 2 + NR * ND                               # mutable part: what the net outputs
        self.RS = self.NOP + 2 * NR + ND + N                     # ROM words per slot
        self.size = self.MUT + N * self.RS

    def pc(self, k): return k
    def reg(self, q, d): return self.N + 2 + q * self.ND + d
    def _slot(self, k): return self.MUT + k * self.RS
    def op(self, k, o): return self._slot(k) + o
    def r(self, k, q): return self._slot(k) + self.NOP + q
    def s(self, k, q): return self._slot(k) + self.NOP + self.NR + q
    def imm(self, k, d): return self._slot(k) + self.NOP + 2 * self.NR + d
    def tgt(self, k, j): return self._slot(k) + self.NOP + 2 * self.NR + self.ND + j


# ------------------------------------------------------------------ circuit
def build_cpu_circuit(N=16, NR=4, ND=5):
    """-> (compiled net, spec). The net maps the full state [size] to the next mutable part [MUT]."""
    sp = CPUSpec(N, NR, ND); net = Net(sp.size); A, I, sel = net.AND, net.inp, net.sel
    pc = [I(sp.pc(k)) for k in range(N)]
    halt, steps = I(sp.HALT), I(sp.STEPS); run = 1 - halt
    reg = [[I(sp.reg(q, d)) for d in range(ND)] for q in range(NR)]

    # fetch / decode: the current slot's fields (pc is one-hot, so each field is a sum of per-slot ANDs)
    f = {o: lsum(A(pc[k], I(sp.op(k, oi))) for k in range(N)) for oi, o in enumerate(OPS)}
    rd = [lsum(A(pc[k], I(sp.r(k, q))) for k in range(N)) for q in range(NR)]
    rs = [lsum(A(pc[k], I(sp.s(k, q))) for k in range(N)) for q in range(NR)]
    imm = [lsum(sel(I(sp.imm(k, d)), pc[k]) for k in range(N)) for d in range(ND)]
    tgt = [lsum(A(pc[k], I(sp.tgt(k, j))) for k in range(N)) for j in range(N)]

    # operands: X = register r, Y = register s
    X = [lsum(sel(reg[q][d], rd[q]) for q in range(NR)) for d in range(ND)]
    Y = [lsum(sel(reg[q][d], rs[q]) for q in range(NR)) for d in range(ND)]

    # execute
    add = net.resolve([X[d] + Y[d] for d in range(ND)])[:ND]                  # carry out dropped: mod 10^ND
    sd, sb = net.resolve_sub([X[d] - Y[d] for d in range(ND)])
    sub = [sel(sd[d], 1 - sb) for d in range(ND)]                             # borrow -> 0 (saturating)
    dd, db = net.resolve_sub([X[0] - 1] + X[1:])
    dec = [sel(dd[d], 1 - db) for d in range(ND)]
    res = [sel(imm[d], f["SET"]) + sel(Y[d], f["MOV"]) + sel(add[d], f["ADD"]) + sel(sub[d], f["SUB"]) +
           sel(dec[d], f["DEC"]) for d in range(ND)]

    # write back
    wr = lsum(f[o] for o in WRITES)
    w = [A(run, wr, rd[q]) for q in range(NR)]
    new_reg = [[sel(res[d], w[q]) + sel(reg[q][d], 1 - w[q]) for d in range(ND)] for q in range(NR)]

    # next pc / halt / steps
    zero = 1 - net.ge(lsum(X), 1)
    jump = A(f["JZ"], zero) + f["JMP"]
    fh = 1 - lsum(f.values())                                                  # HALT: empty slot or pc past the end
    j_eff, s_eff = A(run, jump), A(run, 1 - jump - fh)
    stay = 1 - j_eff - s_eff
    pc_next = [A(j_eff, tgt[j]) + (A(s_eff, pc[j - 1]) if j else 0) + A(stay, pc[j]) for j in range(N)]
    outs = pc_next + [halt + A(run, fh), steps + run] + [x for q in range(NR) for x in new_reg[q]]
    return compile_net(net, outs), sp


# ------------------------------------------------------------------ programs: assembler, encoder, reference interpreter
def assemble(prog):
    """[("SET", r, imm) | ("MOV"|"ADD"|"SUB", r, s) | ("DEC", r) | ("JZ", r, t) | ("JMP", t) | ("HALT",)]
    -> slots (op or None, r, s, imm, tgt); unused fields None."""
    out = []
    for ins in prog:
        o, a = ins[0], ins[1:]
        out.append({"SET": lambda: ("SET", a[0], None, a[1], None), "MOV": lambda: ("MOV", a[0], a[1], None, None),
                    "ADD": lambda: ("ADD", a[0], a[1], None, None), "SUB": lambda: ("SUB", a[0], a[1], None, None),
                    "DEC": lambda: ("DEC", a[0], None, None, None), "JZ": lambda: ("JZ", a[0], None, None, a[1]),
                    "JMP": lambda: ("JMP", None, None, None, a[0]),
                    "HALT": lambda: (None, None, None, None, None)}[o]())
    return out


def encode(sp, slots, regs, pc=0, halt=0, steps=0):
    """-> list of floats [sp.size]. pc = sp.N means 'past the end' (all-zero one-hot)."""
    x = [0.0] * sp.size
    if pc < sp.N: x[sp.pc(pc)] = 1.0
    x[sp.HALT] = float(halt); x[sp.STEPS] = float(steps)
    for q, v in enumerate(regs):
        for d in range(sp.ND): x[sp.reg(q, d)] = float(v // 10 ** d % 10)
    assert len(slots) <= sp.N
    for k, (o, r, s, imm, t) in enumerate(slots):
        if o is not None: x[sp.op(k, OPS.index(o))] = 1.0
        if r is not None: x[sp.r(k, r)] = 1.0
        if s is not None: x[sp.s(k, s)] = 1.0
        if imm is not None:
            for d in range(sp.ND): x[sp.imm(k, d)] = float(imm // 10 ** d % 10)
        if t is not None: x[sp.tgt(k, t)] = 1.0
    return x


def decode(sp, x):
    """mutable part (or full state) -> (pc, halt, steps, regs); pc = N when the one-hot is all zero."""
    x = [float(v) for v in x[:sp.MUT]]
    hot = [k for k in range(sp.N) if x[k] == 1.0]
    assert all(x[k] in (0.0, 1.0) for k in range(sp.N)) and len(hot) <= 1, "pc not one-hot"
    regs = [sum(int(x[sp.reg(q, d)]) * 10 ** d for d in range(sp.ND)) for q in range(sp.NR)]
    assert all(0 <= x[sp.reg(q, d)] <= 9 for q in range(sp.NR) for d in range(sp.ND)), "digit out of range"
    return (hot[0] if hot else sp.N, int(x[sp.HALT]), int(x[sp.STEPS]), regs)


def ref_step(sp, slots, st):
    """Plain-Python reference: one instruction. st = (pc, halt, steps, regs)."""
    pc, halt, steps, R = st; R = list(R); top = 10 ** sp.ND
    if halt: return st
    o, r, s, imm, t = slots[pc] if pc < len(slots) else (None,) * 5
    nxt = pc + 1
    if o == "SET": R[r] = imm
    elif o == "MOV": R[r] = R[s]
    elif o == "ADD": R[r] = (R[r] + R[s]) % top
    elif o == "SUB": R[r] = max(R[r] - R[s], 0)
    elif o == "DEC": R[r] = max(R[r] - 1, 0)
    elif o == "JZ": nxt = t if R[r] == 0 else pc + 1
    elif o == "JMP": nxt = t
    else: halt, nxt = 1, pc                                       # HALT, empty slot, or past the end
    return (min(nxt, sp.N), halt, steps + 1, R)


def ref_run(sp, slots, regs, budget):
    st = (0, 0, 0, list(regs))
    while not st[1] and st[2] < budget: st = ref_step(sp, slots, st)
    return st


def random_slots(sp, r, p_halt=0.06):
    """Every field filled with a valid random value, used or not: the circuit must ignore unused fields."""
    return [(None if r.random() < p_halt else r.choice(OPS), r.randrange(sp.NR), r.randrange(sp.NR),
             r.randrange(10 ** sp.ND) if r.random() < 0.5 else r.randrange(20), r.randrange(sp.N)) for _ in range(sp.N)]


# ------------------------------------------------------------------ task programs (operands preloaded in registers)
def prog_mul_add(a, b, c):
    """(a*b)+c: r2 = c; add a to r2, b times.            out r2; steps 4b + 2"""
    return assemble([("JZ", 1, 4), ("ADD", 2, 0), ("DEC", 1), ("JMP", 0), ("HALT",)]), [a, b, c, 0], 2


def prog_sum(n, c):
    """sum(1..n)+c: r1 = c; add n, n-1, .., 1.           out r1; steps 4n + 2"""
    return assemble([("JZ", 0, 4), ("ADD", 1, 0), ("DEC", 0), ("JMP", 0), ("HALT",)]), [n, c, 0, 0], 1


def prog_gcd(a, b, c):
    """gcd(a,b)+c by repeated subtraction (a, b >= 1; a or b = 0 never halts -> timeout). r3 is scratch. out r2"""
    return assemble([("MOV", 3, 0), ("SUB", 3, 1), ("JZ", 3, 5), ("MOV", 0, 3), ("JMP", 0),       # a > b: a -= b
                     ("MOV", 3, 1), ("SUB", 3, 0), ("JZ", 3, 10), ("MOV", 1, 3), ("JMP", 0),      # b > a: b -= a
                     ("ADD", 2, 0), ("HALT",)]), [a, b, c, 0], 2


def prog_fib(n, c):
    """fib(n)+c (F0 = 0, F1 = 1): r1, r2 = consecutive Fibonacci numbers, two iterations per loop. out r3"""
    return assemble([("JZ", 0, 7), ("ADD", 1, 2), ("DEC", 0), ("JZ", 0, 9), ("ADD", 2, 1), ("DEC", 0), ("JMP", 0),
                     ("ADD", 3, 1), ("HALT",), ("ADD", 3, 2), ("HALT",)]), [n, 0, 1, c], 3


def fib(n):
    a, b = 0, 1
    for _ in range(n): a, b = b, a + b
    return a


def _gcd(a, b):
    while b: a, b = b, a % b
    return a


TASKS = {                                    # name: (builder, input sampler, expected value)
    "mul_add": (prog_mul_add, lambda r: (r.randint(11, 29), r.randint(3, 9), r.randint(10, 99)), lambda a, b, c: a * b + c),
    "sum": (prog_sum, lambda r: (r.randint(1, 30), r.randint(10, 99)), lambda n, c: n * (n + 1) // 2 + c),
    "gcd": (prog_gcd, lambda r: (r.randint(1, 99), r.randint(1, 99), r.randint(10, 99)), lambda a, b, c: _gcd(a, b) + c),
    "fib": (prog_fib, lambda r: (r.randint(0, 24), r.randint(10, 99)), lambda n, c: fib(n) + c),
}


# ------------------------------------------------------------------ torch: the step and the halt loops
class CPU:
    """Batched compiled CPU. state: float tensor [..., sp.size]."""

    def __init__(self, N=16, NR=4, ND=5, dev="cpu", sparse=True):
        import torch
        from micromachines.hdl import ReLUNet
        comp, self.sp = build_cpu_circuit(N, NR, ND)
        self.net = ReLUNet(comp, sparse=sparse).to(dev); self.dev = dev; self.torch = torch
        self.n_layers = len(comp["layers"])

    def state(self, items):
        """items: list of (slots, regs) -> [B, size]"""
        return self.torch.tensor([encode(self.sp, s, g) for s, g in items], dtype=self.torch.float32, device=self.dev)

    def step(self, x):
        return self.torch.cat([self.net(x), x[..., self.sp.MUT:]], -1)

    def run_var(self, x, budget):
        """Data-dependent loop: only the items still running are stepped; stops when all halt or at the budget.
        -> (final state, G [B] = 1 if halted else 0 (timeout: silent), steps [B])."""
        x = x.clone(); sp = self.sp
        for _ in range(budget):
            act = (x[:, sp.HALT] == 0) & (x[:, sp.STEPS] < budget)
            if not act.any(): break
            x[act] = self.step(x[act])
        return x, x[:, sp.HALT].clone(), x[:, sp.STEPS].long()

    def run_fixed(self, x, budget):
        """Fixed loop for graph capture: always `budget` steps, no data-dependent control flow (a halted state is a
        fixed point of the step)."""
        for _ in range(budget): x = self.step(x)
        return x, x[:, self.sp.HALT].clone(), x[:, self.sp.STEPS].long()

    def reg_value(self, x, q):
        """[B] integer value of register q."""
        sp = self.sp
        d = x[:, sp.reg(q, 0):sp.reg(q, 0) + sp.ND].long()
        return (d * (10 ** self.torch.arange(sp.ND, device=x.device))).sum(-1)

    def reg_digits(self, x, q, G):
        """[B, ND] digits of register q, gated: zeros (silent) where G = 0."""
        sp = self.sp
        return x[:, sp.reg(q, 0):sp.reg(q, 0) + sp.ND] * G[:, None]


if __name__ == "__main__":
    import statistics
    cpu = CPU()
    print(f"circuit: {cpu.net.n_units} units, {cpu.net.nnz} nonzero weights, {cpu.n_layers} ReLU layers; "
          f"state {cpu.sp.size} (mutable {cpu.sp.MUT}, ROM {cpu.sp.size - cpu.sp.MUT})")
    r = random.Random(0)
    for name, (build, sample, want) in TASKS.items():
        args = [sample(r) for _ in range(500)]
        progs = [build(*a) for a in args]
        x, G, st = cpu.run_var(cpu.state([(s, g) for s, g, _ in progs]), 4096)
        ok = sum(int(cpu.reg_value(x[i:i + 1], progs[i][2])) == want(*args[i]) for i in range(len(args)))
        s = st.tolist()
        print(f"{name:8s} acc {ok}/{len(args)} halted {int(G.sum())} steps min {min(s)} median "
              f"{statistics.median(s)} max {max(s)}")
