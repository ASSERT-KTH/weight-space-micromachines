"""CPU v2 on the GPU: a batch of independent CPUs (one per row), each running the same program, one token per call.

Fast backend: one Triton program per row executes the ISA directly (int32), until HALT or a step budget. It computes
exactly what the compiled ReLU step (cpu2.build_cpu2) computes on every state that meets the ISA preconditions
(tests/test_cpu2.py: circuit == reference interpreter; tests/test_cpu2_gpu.py: this kernel == reference interpreter);
the circuit backend (CircuitCPU below) evaluates the compiled weights themselves and is used to check that on real
streams and to measure its cost.

State per row: R [NR] and MEM [NM] (int32). Per token: R1 = input word, R2 = 0, pc = 0; output = R2 at HALT
(0 on timeout, which is counted).
"""
import os, sys
import torch, triton, triton.language as tl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu2 as C

OPC = {o: i for i, o in enumerate(C.OPS)}


@triton.jit
def _run_one(Rb, Mb, rom, budget):
    """Run the program from pc 0 until HALT or budget; returns (steps, halted)."""
    pc = 0
    n = 0
    running = 1
    halted = 0
    while running == 1:
        base = rom + pc * 8
        op = tl.load(base)
        d = tl.load(base + 1)
        a = tl.load(base + 2)
        b = tl.load(base + 3)
        imm = tl.load(base + 4)
        tgt = tl.load(base + 5)
        X = tl.load(Rb + a)
        Y = tl.load(Rb + b) + imm
        n += 1
        nxt = pc + 1
        if op == 0:                                   # HALT
            running = 0
            halted = 1
        elif op <= 6:                                 # ADD SUB MUL DIV MOD LD (write R[d])
            if op == 1:
                v = X + Y
            elif op == 2:
                v = tl.maximum(X - Y, 0)
            elif op == 3:
                v = X * Y
            elif op == 4:
                v = X // tl.maximum(Y, 1)
            elif op == 5:
                v = X % tl.maximum(Y, 1)
            else:
                v = tl.load(Mb + X + Y)
            if d != 0:
                tl.store(Rb + d, v)
        elif op == 7:                                 # ST
            tl.store(Mb + X + Y, tl.load(Rb + d))
        elif op == 8:
            if X < Y:
                nxt = tgt
        elif op == 9:
            if X >= Y:
                nxt = tgt
        elif op == 10:
            if X == Y:
                nxt = tgt
        elif op == 11:
            if X != Y:
                nxt = tgt
        elif op == 12:
            nxt = tgt
        else:                                         # JR
            nxt = X + Y
        pc = nxt
        if n >= budget:
            running = 0
    return n, halted


@triton.jit
def _step_kernel(code, out, nsteps, R, M, rom, budget, NR: tl.constexpr, NM: tl.constexpr):
    row = tl.program_id(0)
    Rb = R + row * NR
    Mb = M + row * NM
    tl.store(Rb + 1, tl.load(code + row))
    tl.store(Rb + 2, 0)
    n, halted = _run_one(Rb, Mb, rom, budget)
    o = tl.load(Rb + 2)
    tl.store(out + row, tl.where(halted == 1, o, 0))
    tl.store(nsteps + row, tl.where(halted == 1, n, -n))


@triton.jit
def _seq_kernel(codes, outs, nsteps, R, M, rom, rows, T, budget, NR: tl.constexpr, NM: tl.constexpr):
    """Rows rows[pid]: run every token of codes[pid, :T] in order; outs[pid, t] = output."""
    pid = tl.program_id(0)
    row = tl.load(rows + pid)
    Rb = R + row * NR
    Mb = M + row * NM
    tot = 0
    for t in range(T):
        tl.store(Rb + 1, tl.load(codes + pid * T + t))
        tl.store(Rb + 2, 0)
        n, halted = _run_one(Rb, Mb, rom, budget)
        o = tl.load(Rb + 2)
        tl.store(outs + pid * T + t, tl.where(halted == 1, o, 0))
        tot += tl.where(halted == 1, n, -1000000)
    tl.store(nsteps + pid, tot)


def rom_tensor(prog, sp, dev):
    r = torch.zeros(sp.N, 8, dtype=torch.int32)
    for k, (o, d, a, b, imm, t) in enumerate(prog.rom):
        r[k, :6] = torch.tensor([OPC[o], d, a, b, imm, t], dtype=torch.int32)
    return r.to(dev).contiguous()


class CPUBank:
    """B_max independent CPUs running one program. step(codes, B): one token on rows [0, B)."""

    def __init__(self, prog, B_max, dev="cuda", sp=None, budget=20000):
        self.sp = sp or C.Spec2()
        assert len(prog.rom) <= self.sp.N and prog.nreg <= self.sp.NR and len(prog.mem) <= self.sp.NM
        self.prog, self.B_max, self.dev, self.budget = prog, B_max, dev, budget
        self.rom = rom_tensor(prog, self.sp, dev)
        m0 = torch.zeros(self.sp.NM, dtype=torch.int32); m0[:len(prog.mem)] = torch.tensor(prog.mem, dtype=torch.int32)
        self.mem0 = m0.to(dev)
        self.R = torch.zeros(B_max, self.sp.NR, dtype=torch.int32, device=dev)
        self.M = self.mem0[None].repeat(B_max, 1).contiguous()
        self.out = torch.zeros(B_max, dtype=torch.int32, device=dev)
        self.nsteps = torch.zeros(B_max, dtype=torch.int32, device=dev)

    def reset(self, rows):
        self.R[rows] = 0
        self.M[rows] = self.mem0

    def step(self, codes, B):
        """codes (B,) int32 -> outputs (B,) int32 (0 = silent). nsteps < 0 marks a timeout."""
        _step_kernel[(B,)](codes.to(torch.int32).contiguous(), self.out, self.nsteps, self.R, self.M, self.rom, self.budget,
                           NR=self.sp.NR, NM=self.sp.NM, num_warps=1)
        return self.out[:B]

    def run_seq(self, codes, rows):
        """codes (n, T) for state rows `rows` (n,), from their current state -> outputs (n, T), total steps (n,)."""
        n, T = codes.shape
        outs = torch.zeros(n, T, dtype=torch.int32, device=self.dev); ns = torch.zeros(n, dtype=torch.int32, device=self.dev)
        if n and T:
            _seq_kernel[(n,)](codes.to(torch.int32).contiguous(), outs, ns, self.R, self.M, self.rom,
                              rows.to(torch.int32).contiguous(), T, self.budget, NR=self.sp.NR, NM=self.sp.NM, num_warps=1)
        return outs, ns

    def gather(self, idx, n):
        self.R[:n] = self.R[idx]; self.M[:n] = self.M[idx]

    def state_tensors(self):
        return [self.R, self.M]


class CircuitCPU:
    """The compiled ReLU step itself (cpu2.build_cpu2), looped per token: slow, for checking and cost measurement."""

    def __init__(self, prog, dev="cuda", sp=None, budget=20000):
        from micromachines.hdl import ReLUNet
        self.sp = sp or C.Spec2(); self.prog, self.dev, self.budget = prog, dev, budget
        comp = C.build_cpu2(self.sp)
        self.net = ReLUNet(comp).to(dev)
        self.stats = C.circuit_stats(comp)
        self.romvec = torch.tensor(C.encode(self.sp, prog.rom, [0] * self.sp.NR, [0] * self.sp.NM)[self.sp.ROM0:], device=dev)

    @torch.no_grad()
    def run_seq(self, codes):
        """codes (n, T) from a fresh state -> outputs (n, T), steps (n,)."""
        sp = self.sp; n, T = codes.shape
        mut = torch.zeros(n, sp.MUT, device=self.dev)
        mut[:, sp.M0:sp.M0 + len(self.prog.mem)] = torch.tensor(self.prog.mem, dtype=torch.float32, device=self.dev)
        outs = torch.zeros(n, T, dtype=torch.int32, device=self.dev); tot = torch.zeros(n, dtype=torch.long, device=self.dev)
        rom = self.romvec[None].expand(n, -1)
        for t in range(T):
            mut[:, sp.PC] = 0; mut[:, sp.HALT] = 0; mut[:, sp.STEPS] = 0
            mut[:, sp.reg(1)] = codes[:, t].float(); mut[:, sp.reg(2)] = 0
            for _ in range(self.budget):
                mut = self.net(torch.cat([mut, rom], 1))
                if bool((mut[:, sp.HALT] > 0.5).all()): break
            outs[:, t] = mut[:, sp.reg(2)].round().int() * (mut[:, sp.HALT] > 0.5)
            tot += mut[:, sp.STEPS].long()
        return outs, tot
