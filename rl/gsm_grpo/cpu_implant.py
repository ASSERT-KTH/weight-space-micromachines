"""Drop-in replacement for CalcImplant (implant.py): the same reader (calc_s4's exact 0/1 input symbols on the live
embedding) and the same write directions (out_dirs * gain, veto row, OS row 0), but stack 1 + attention hop + stack 2
are replaced by ONE universal CPU (loopcpu/cpu2.py) running the program loopcpu/progs/calc_s4.py, one token per call.

The program reproduces calc_s4's e exactly (loopcpu/check_calc.py, tests/test_cpu2_gpu.py). The CPU runs on the fast
backend (loopcpu/cpu2_gpu.py; = the compiled circuit on every valid state, tests/test_cpu2.py).

Interface as CalcImplant: step(emb, B) -> e (B, 14) | prime_rows(emb_tail, rows) | gather(idx, n) | full(emb) |
state_tensors() | K, W (K + W = context tokens used by prime / full), n_out, D, fk = None, M.emit(emb)."""
import os, sys, torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('WSM_ROOT', os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'loopcpu')); sys.path.insert(0, os.path.join(REPO, 'loopcpu', 'progs'))
from micromachines import attach                      # noqa: E402
import minic, cpu2_gpu                                # noqa: E402
from implant import VETO, MACHINE                     # noqa: E402

# calc_s4 reader symbols -> the CPU's input word (a fixed linear map; loopcpu/check_calc.py)
WORD = {**{str(d): d + 1 for d in range(10)}, '+': 11, '-': 12, '*': 13, 'X2': 14, '/': 15, '.': 16, 'N+': 17, 'N-': 18,
        'N*': 19, 'N/': 20, 'CE': 21, 'CSN': 22, 'CS': 23, 'OS': 1, 'OE': 1, 'SP': 0}
PROG = os.path.join(REPO, 'loopcpu', 'progs', 'calc_s4.py')


class CPUCalcImplant:
    def __init__(self, hf_model, tok, B_max, machine=MACHINE, fused=None, random=None, rseed=12345, prog=PROG,
                 budget=20000, B_full=1024):
        assert machine == 'calc_s4'
        A = attach(hf_model, tok, machines=(machine,), veto=VETO, veto_machines=(machine,), zero_os=True)
        A.detach()
        self.A, self.R = A, A.nets[machine]               # used for its reader and write directions only
        R = self.R; dev = R.reader_w.device; self.dev = dev
        from micromachines.circuits.calc import SYMS
        self.wvec = torch.tensor([float(WORD[s]) for s in SYMS], device=dev)
        self.n_out = R.out_dirs.shape[0]
        self.D = (R.out_dirs * R.gain).float()
        self.K, self.W = 54, 54                            # context for prime / full: the program looks back <= 103 tokens
        self.fk = None; self.last_w = None; self.M = self
        self.prog = minic.compile_file(prog)
        self.bank = cpu2_gpu.CPUBank(self.prog, B_max, dev=dev, budget=budget)
        self.scratch = cpu2_gpu.CPUBank(self.prog, B_full, dev=dev, budget=budget)
        self.ar = torch.arange(1, self.n_out + 1, device=dev, dtype=torch.int32)
        self.random = random
        if random:
            assert random == 'digits', 'the CPU implant supports the digits control only'
            self.randomize('digits', rseed)

    @torch.no_grad()
    def randomize(self, which, seed):
        """Same control as CalcImplant.randomize('digits'): digit write directions permuted by a fixed derangement."""
        g = torch.Generator().manual_seed(seed)
        while True:
            p = torch.randperm(10, generator=g)
            if not (p == torch.arange(10)).any(): break
        od = self.R.out_dirs
        od[:10] = od[p.to(od.device)].clone()
        self.D = (od * self.R.gain).float()
        self.digit_perm = p.tolist()

    def codes(self, emb):
        return (self.R.symbols(emb).float() @ self.wvec).round().to(torch.int32)

    def onehot(self, out):
        return (out[..., None] == self.ar).float()

    def state_tensors(self):
        return self.bank.state_tensors()

    @torch.no_grad()
    def prime_rows(self, emb_tail, rows):
        """emb_tail (N, Lt, d); rows (N,): fresh CPUs run over the tail; returns e at the last position (N, n_out)."""
        self.bank.reset(rows)
        outs, ns = self.bank.run_seq(self.codes(emb_tail), rows)
        return self.onehot(outs[:, -1])

    def step(self, emb, B):
        return self.onehot(self.bank.step(self.codes(emb), B))

    def gather(self, idx, n):
        self.bank.gather(idx, n)

    @torch.no_grad()
    def full(self, emb):
        """Teacher-forced: e at every position of emb (N, T, d), fresh CPUs (= decode from an empty window)."""
        N, T = emb.shape[:2]
        if N > self.scratch.B_max:
            self.scratch = cpu2_gpu.CPUBank(self.prog, N, dev=self.dev, budget=self.bank.budget)
        rows = torch.arange(N, device=self.dev)
        self.scratch.reset(rows)
        outs, ns = self.scratch.run_seq(self.codes(emb), rows)
        return self.onehot(outs)

    def emit(self, emb):                                  # engine prefill: imp.M.emit(emb_tail)[0]
        return self.full(emb), None
