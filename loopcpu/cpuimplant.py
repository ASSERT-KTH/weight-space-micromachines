"""Step 3c implant: token reader -> looping CPU -> variable-width latent writer (see progreader.py for the circuit).

    imp = CPUImplant(model, tok, Wbank, budget=1024); imp.reset(); imp.attach(model, L); model.generate(...)
    imp.calls: per forward call, (batch row, position, family, P or -1 on timeout, steps) of every CPU call (logging)
"""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "latent_write"))
from micromachines.hdl import ReLUNet
from implant import make_reader, reader_ids, BIGM
import progreader as pr
from cpu import CPU


class Core(nn.Module):
    """The compiled pipeline on symbol flags: sym [B, T, NS] (+ a history of KP rows) -> F [B, T, NSLOT*FB], G [B, T, 1]."""

    def __init__(self, budget=1024, dev="cpu"):
        super().__init__()
        self.cpu = CPU(dev=dev); sp = self.cpu.sp; self.sp = sp
        self.reader = ReLUNet(pr.build_reader()).to(dev)
        self.out = ReLUNet(pr.build_out(sp)).to(dev)
        self.slot = ReLUNet(pr.build_slot()).to(dev)
        M, c0 = pr.load_map(sp)
        self.register_buffer("M", M.to(dev)); self.register_buffer("c0", c0.to(dev))
        self.budget = budget; self.calls = []

    @torch.no_grad()
    def forward(self, sym, hist):
        B, T, NS = sym.shape; KP = pr.KP
        allx = torch.cat([hist, sym], 1)
        win = allx.unfold(1, KP + 1, 1).permute(0, 1, 3, 2).reshape(B, T, (KP + 1) * NS)
        rd = self.reader(win)                                                     # [B, T, RD_OUT]
        cpf = rd.new_zeros(B, T, pr.CPF)
        idx = (rd[..., 0] > 0.5).nonzero(as_tuple=False)
        if len(idx):
            r = rd[idx[:, 0], idx[:, 1]]
            x0 = r @ self.M + self.c0                                             # load: ROM + operands, PC = 0
            x, G, steps = self.cpu.run_var(x0, self.budget)
            sp = self.sp
            oin = torch.cat([r[:, 1:1 + len(pr.FAMS)], x[:, sp.HALT:sp.HALT + 1], x[:, sp.reg(0, 0):sp.reg(0, 0) + sp.NR * sp.ND]], -1)
            cpf[idx[:, 0], idx[:, 1]] = self.out(oin)
            fam = r[:, 1:1 + len(pr.FAMS)].argmax(-1)
            P = sum(self.cpu.reg_value(x, q) * (fam == fi).long() for fi, f in enumerate(pr.FAMS) for q in [pr.OUTREG[f]])
            self.calls.append(torch.stack([idx[:, 0], idx[:, 1], fam, torch.where(G > 0.5, P, -1), steps], -1).cpu())
        si = torch.cat([cpf, rd[..., -pr.MMAX:]], -1)                             # [B, T, SLOT_IN]
        si = torch.cat([si, si.new_zeros(B, pr.NSLOT, pr.SLOT_IN)], 1)            # lookahead beyond the chunk reads 0
        look = si[:, 1:].unfold(1, pr.NSLOT, 1)[:, :T].permute(0, 1, 3, 2).reshape(B, T, pr.NSLOT * pr.SLOT_IN)
        o = self.slot(look)
        return o[..., :-1], o[..., -1:]


class CPUImplant(nn.Module):
    def __init__(self, model, tok, Wbank, budget=1024):
        super().__init__()
        dev = model.device; sp = pr.ReaderSpec
        Wr, br = make_reader(model.get_input_embeddings().weight.detach(), reader_ids(tok, sp), sp.SYMS)
        self.register_buffer("Wr", Wr.float()); self.register_buffer("br", br.float())
        self.core = Core(budget, dev)
        self.Wbank = {l: w.to(dev).float() for l, w in Wbank.items()}
        self.NF = pr.NSLOT * pr.FB
        assert all(w.shape[0] == self.NF for w in self.Wbank.values())
        self.override = None; self.handles = []; self.L = None
        self.reset()

    def reset(self):
        self.hist = None; self.sym = None; self.last = None; self.maxabs = 0.0; self.core.calls = []

    def attach(self, model, L):
        self.detach_(); self.L = L
        self.handles = [model.get_input_embeddings().register_forward_hook(self._emb),
                        model.model.layers[L].register_forward_pre_hook(self._write, with_kwargs=True)]
        return self

    def detach_(self):
        for h in self.handles: h.remove()
        self.handles = []

    @torch.no_grad()
    def _emb(self, mod, args, out):
        sym = torch.clamp(Fn.linear(out.float(), self.Wr, self.br), 0, 1)
        if self.hist is None: self.hist = sym.new_zeros(sym.shape[0], pr.KP, sym.shape[2])
        self.sym = sym; self._h0 = self.hist
        self.hist = torch.cat([self.hist, sym], 1)[:, -pr.KP:]

    @torch.no_grad()
    def _write(self, mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        F, G = self.core(self.sym, self._h0)
        if self.override is not None: F, G = self.override(F, G)
        self.last = (F, G)
        hf = h.float(); self.maxabs = max(self.maxabs, hf.abs().max().item())       # CHECK ONLY (big-M margin)
        off = BIGM * (1 - G)
        gh = Fn.relu(hf - off) - Fn.relu(-hf - off)
        out = ((hf - gh) + F @ self.Wbank[self.L]).to(h.dtype)
        if args: return (out,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = out; return args, kwargs

    @property
    def calls(self):
        return torch.cat(self.core.calls) if self.core.calls else torch.zeros(0, 5, dtype=torch.long)
