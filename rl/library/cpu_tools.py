"""Drop-in replacement for lib_engine.BBHTool: the same reader (the tool's exact 0/1 input symbols on the frozen embedding
snapshot E0) and the same write directions (out_dirs * gain, optionally deranged), but the tool's stack 1 + attention hop +
stack 2 are replaced by ONE universal CPU (loopcpu/cpu2.py) running the tool's program loopcpu/progs/<tool>.py, one token
per call. Each program reproduces its tool's e exactly (loopcpu/check_bbh.py on loopcpu/bbh_ref_streams.py streams).

Interface as BBHTool: name, M (the tool's Micromachine: reader, out_dirs), K, Wn, Kt (= K + W context tokens for prime /
full), NS, n_out, D, perm, dS, fast1 = None, step(emb, B) -> e (B, n_out) | prime_rows(emb_tail, rows) | full(emb) |
gather(idx, n) | state_tensors() | check_exact(emb_seq)."""
import os, sys, importlib.util, torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('WSM_ROOT', os.path.dirname(os.path.dirname(HERE)))
LOOP = os.path.join(REPO, 'loopcpu')
for p in (LOOP, os.path.join(LOOP, 'progs')):
    if p not in sys.path: sys.path.insert(0, p)
import minic, cpu2_gpu                                # noqa: E402

PROGS = {'track_gen': 'track_gen', 'order_gen': 'order_gen', 'interval_gen': 'interval_gen', 'turtle_gen': 'turtle_gen',
         'truth_gen': 'truth_gen', 'expr_gen': 'expr_gen', 'calc_gen': 'calc_gen', 'bool_gen': 'bool_gen'}


def load_weights(prog_name):
    spec = importlib.util.spec_from_file_location(f'{prog_name}_codes', os.path.join(LOOP, 'progs', f'{prog_name}_codes.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.WEIGHTS


class CPUTool:
    def __init__(self, name, M, B_max, syms, perm=None, budget=1000000, B_full=256):
        self.name, self.M = name, M
        base = name.split('~')[0]
        dev = M.reader_w.device; self.dev = dev
        self.K, self.Wn, self.NS = M.K, M.W, M.NS
        self.Kt = M.K + M.W
        self.n_out = M.out_dirs.shape[0]
        D = (M.out_dirs * M.gain).float()
        self.perm = perm
        if perm is not None: D = D[perm]
        self.D = D.contiguous()
        self.dS = 0; self.fast1 = None
        Wt = load_weights(PROGS[base])
        for s in Wt: assert s in syms, f'{name}: unknown symbol {s} in its code map'
        self.wvec = torch.tensor([float(Wt.get(s, 0)) for s in syms], device=dev)
        self.prog = minic.compile_file(os.path.join(LOOP, 'progs', PROGS[base] + '.py'))
        self.bank = cpu2_gpu.CPUBank(self.prog, B_max + 1, dev=dev, budget=budget)
        self.scratch = cpu2_gpu.CPUBank(self.prog, B_full, dev=dev, budget=budget)
        self.ar = torch.arange(1, self.n_out + 1, device=dev, dtype=torch.int32)

    def codes(self, emb):
        return (self.M.symbols(emb).float() @ self.wvec).round().to(torch.int32)

    def onehot(self, out):
        return (out[..., None] == self.ar).float()

    def state_tensors(self):
        return self.bank.state_tensors()

    @torch.no_grad()
    def check_exact(self, emb_seq):
        return True

    def step(self, emb, B):
        return self.onehot(self.bank.step(self.codes(emb), B))

    @torch.no_grad()
    def prime_rows(self, emb_tail, rows):
        self.bank.reset(rows)
        outs, ns = self.bank.run_seq(self.codes(emb_tail), rows)
        return self.onehot(outs[:, -1])

    @torch.no_grad()
    def full(self, emb):
        N = emb.shape[0]
        if N > self.scratch.B_max:
            self.scratch = cpu2_gpu.CPUBank(self.prog, N, dev=self.dev, budget=self.bank.budget)
        rows = torch.arange(N, device=self.dev)
        self.scratch.reset(rows)
        outs, ns = self.scratch.run_seq(self.codes(emb), rows)
        return self.onehot(outs)

    def gather(self, idx, n):
        self.bank.gather(idx, n)


PROGS['calc_s4'] = 'calc_s4'


class CPUCalc(CPUTool):
    """Drop-in for rl/wiring/implant.CalcImplant (tool 0 of the library: calc_s4 + solved veto, OS row 0): its reader and
    write directions (attach(..., veto) exactly as CalcImplant), the CPU program loopcpu/progs/calc_s4.py in between."""
    def __init__(self, hf_model, tok, B_max, random=None, rseed=12345, budget=1000000):
        from micromachines import attach
        from micromachines.circuits.calc import SYMS
        import implant as _imp                                   # rl/wiring/implant.py (VETO path)
        A = attach(hf_model, tok, machines=('calc_s4',), veto=_imp.VETO, veto_machines=('calc_s4',), zero_os=True)
        A.detach()
        super().__init__('calc_s4', A.nets['calc_s4'], B_max, SYMS, budget=budget)
        self.A = A; self.margins = A.margins
        self.W = self.Wn; self.fk = None; self.last_w = None
        self.random = random
        if random:
            assert random == 'digits'
            g = torch.Generator().manual_seed(rseed)
            while True:
                p = torch.randperm(10, generator=g)
                if not (p == torch.arange(10)).any(): break
            od = self.M.out_dirs
            od[:10] = od[p.to(od.device)].clone()
            self.D = (od * self.M.gain).float(); self.digit_perm = p.tolist()

    def symbols(self, emb):
        return self.M.symbols(emb)

    def step(self, emb, B, tok=None):
        return self.onehot(self.bank.step(self.codes(emb), B))
