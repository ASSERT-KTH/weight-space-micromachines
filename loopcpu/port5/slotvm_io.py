"""Host-side glue for the slot interpreter loopcpu/progs/slotvm.py (the CPU v2 program of SPEC.md).

The port only writes one call's inputs into the CPU's RAM (K slots (op, a, b) and M data words, a data word encoded
into the program's word format: tag, 8 base-1000 limbs of |v|, pos + 1) and reads the result word back; every op,
the control flow and the memory are computed by the CPU program. The RAM image (MEM[16], R[8], the call counter, ...)
persists across the calls of one answer; a fresh answer starts from new_answer().

    vm = SlotVM()
    ram = vm.new_answer()
    w, ram, steps = vm.call(ram, slots, data)            # reference interpreter (cpu2.Machine), pure Python
    w, ram = vm.call_native(ram, slots, data)            # the same source run as plain Python (minic.load_native)
    ws, rams, steps = vm.call_batch(rams, slots_b, data_b, device='cuda')   # many answers at once (cpu2_gpu.CPUBank)
Words are vm_ref words: (v, pos) with v = value * 10^6, or vm_ref.ERR.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
LOOP = os.path.dirname(HERE)
sys.path.insert(0, LOOP); sys.path.insert(0, HERE)
import cpu2 as C
import minic
import vm_ref as V

PROG = os.path.join(LOOP, 'progs', 'slotvm.py')
SPEC = dict(N=1024, NR=64, NM=1024)          # the program: ROM 968, RAM 896, 59 registers
WS, NL = 10, 8
TAG_ERR = 2


def word_to_cells(w):
    """vm_ref word -> the program's 10 cells"""
    if w == V.ERR: return [TAG_ERR] + [0] * 9
    v, pos = int(w[0]), int(w[1])
    m = abs(v)
    if m >= V.LIM: return [TAG_ERR] + [0] * 9         # = vm_ref: an unrepresentable read is ERR
    assert m < V.LIM, f'data value {v} out of range (|v| >= 10^24): not representable in 8 limbs'
    assert -1 <= pos < C.WMAX - 1, f'pos {pos}'
    return [1 if v < 0 else 0] + [(m // 1000 ** i) % 1000 for i in range(NL)] + [pos + 1]


def cells_to_word(c):
    c = [int(x) for x in c]
    if c[0] == TAG_ERR: return V.ERR
    m = sum(c[1 + i] * 1000 ** i for i in range(NL))
    return (-m if c[0] == 1 else m, c[9] - 1)


class SlotVM:
    def __init__(self, spec=None, path=PROG):
        self.path = path
        self.prog = minic.compile_file(path)
        self.sp = spec or C.Spec2(**SPEC)
        st = self.prog.stats()
        assert st['rom'] <= self.sp.N and st['ram'] <= self.sp.NM and st['regs'] <= self.sp.NR, (st, self.sp)
        nat = minic.load_native(path)
        self.base = self.prog.layout['arrays']['RAM'][0]
        self.a_ncall = self.prog.gaddr['ncall']
        g = lambda k: self.base + getattr(nat, k)
        self.a_data, self.a_slots, self.a_out, self.a_R, self.a_mem = g('DW'), g('SL'), g('OW'), g('RW'), g('MW')
        self.ntot = nat.NTOT
        self._banks = {}

    # ------------------------------------------------------------ RAM image
    def new_answer(self):
        return list(self.prog.mem) + [0] * (self.sp.NM - len(self.prog.mem))

    def input_cells(self, slots, data):
        """-> [(address, value)] the port writes for one call"""
        assert len(slots) == V.K and len(data) <= V.M
        wr = []
        for k, (op, a, b) in enumerate(slots):
            assert 0 <= op < C.WMAX and 0 <= a < V.NSRC and 0 <= b < V.NSRC, (op, a, b)
            wr += [(self.a_slots + 3 * k, int(op)), (self.a_slots + 3 * k + 1, int(a)), (self.a_slots + 3 * k + 2, int(b))]
        data = list(data) + [V.ZERO] * (V.M - len(data))
        for k, w in enumerate(data):
            wr += [(self.a_data + WS * k + i, c) for i, c in enumerate(word_to_cells(w))]
        return wr

    def write_inputs(self, ram, slots, data):
        ram = list(ram)
        for a, v in self.input_cells(slots, data): ram[a] = v
        return ram

    def ram_to_word(self, ram, addr=None):
        a = self.a_out if addr is None else addr
        return cells_to_word(ram[a:a + WS])

    def word_to_ram(self, ram, w, addr):
        ram = list(ram); ram[addr:addr + WS] = word_to_cells(w); return ram

    def mem_words(self, ram):
        return [self.ram_to_word(ram, self.a_mem + WS * i) for i in range(V.MEMN)]

    def r_words(self, ram):
        return [self.ram_to_word(ram, self.a_R + WS * i) for i in range(V.NCALL)]

    # ------------------------------------------------------------ one call
    def call(self, ram, slots, data, budget=1 << 30):
        """reference interpreter (cpu2.Machine, asserts the ISA preconditions) -> (word, ram, steps)"""
        m = C.Machine(self.sp, self.prog.rom, self.write_inputs(ram, slots, data))
        out, steps, ok = m.call(1, budget)
        assert ok and out == 1, f'CPU did not halt ({steps} steps)'
        return self.ram_to_word(m.M), m.M, steps

    def call_stepper(self, ram, slots, data, budget=1 << 30):
        """the same with cpu2.ref_step (the circuit's reference step function; slow) -> (word, ram, steps)"""
        st = (0, 0, 0, [0, 1] + [0] * (self.sp.NR - 2), self.write_inputs(ram, slots, data))
        rom = self.prog.rom
        while not st[1] and st[2] < budget: st = C.ref_step(self.sp, rom, st)
        assert st[1], 'no halt'
        return self.ram_to_word(st[4]), st[4], st[2]

    def call_native(self, ram, slots, data):
        """the program source run as plain Python on the same RAM image -> (word, ram)"""
        ram = self.write_inputs(ram, slots, data)
        nat = minic.load_native(self.path)
        nat.RAM[:] = ram[self.base:self.base + self.ntot]
        nat.ncall = ram[self.a_ncall]
        r = nat.on_token(1)
        assert r == 1
        ram[self.base:self.base + self.ntot] = nat.RAM
        ram[self.a_ncall] = nat.ncall
        return self.ram_to_word(ram), ram

    # ------------------------------------------------------------ GPU
    def bank(self, B, device='cuda', budget=1 << 26):
        from cpu2_gpu import CPUBank
        key = (B, str(device))
        if key not in self._banks: self._banks[key] = CPUBank(self.prog, B, device, sp=self.sp, budget=budget)
        return self._banks[key]

    def call_batch(self, rams, slots_b, data_b, device='cuda'):
        """one call on each of len(rams) independent answers (CPUBank, one CPU per row) -> (words, rams, steps)"""
        import torch
        n = len(rams)
        bk = self.bank(n, device)
        M = torch.tensor([self.write_inputs(r, s, d) for r, s, d in zip(rams, slots_b, data_b)], dtype=torch.int32)
        bk.M[:n] = M.to(bk.dev)
        bk.R[:n] = 0
        rows = torch.arange(n, device=bk.dev)
        outs, ns = bk.run_seq(torch.ones(n, 1, dtype=torch.int32, device=bk.dev), rows)
        assert bool((outs[:, 0] == 1).all()) and bool((ns > 0).all()), 'a CPU timed out'
        Mh = bk.M[:n].cpu().tolist()
        return [self.ram_to_word(r) for r in Mh], Mh, ns.cpu().tolist()
