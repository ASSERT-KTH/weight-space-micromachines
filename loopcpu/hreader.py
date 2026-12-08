"""Latent port: read the operands of `(a*b)+c` from the host's hidden states, mux them with the exact token reader,
compute P = a*b in a compiled circuit, and write P with the latent_write writer bank.

Per forward call of the frozen host (prefill; the pattern never completes during decode):
  1. token reader (exact, as latent_write): symbol flags clamp(E_tok Wr^T + br, 0, 1) for digits, ` (`/`(`, `*`,
     `*`-merged tokens (`*s`, `*n`, `*t`), `)+`; a window of offsets -KP..+KF around every position.
  2. latent port, entering block R (R <= L): z = h_R W + b, one ridge probe per operand digit (a tens, a units, b),
     30 logits per position; snap: argmax one-hot per digit, valid = (top1 - top2 >= tau) per digit. Snap and margin
     are fixed torch ops (argmax / topk / compare), not ReLU units. The port's value is read at the `)+` token
     (read_off = 0) or the token before it (read_off = -1).
  3. circuit (hdl, written, not trained), at every position s, for each slot i = 1..4 (s = CP - 5 + i):
       trig_i = [`)+` at CP] AND [` (` at CP-k, k in 4..9] AND [a `*`-token in between]
       a_tok  = ` (` d d `*`|`*x` at CP-5..CP-2 (a written as two digits), b_tok = `*` d at CP-2..CP-1
       per operand: digits from tokens or from the port, by policy:
         T        tokens only (both operands literal; = the shipped implant on literal items)
         L        port only
         TL       token if that operand is literal, else port (mux, a few gates per digit)
         TLagree  as TL, but a literal operand also needs the port to be valid and to agree
       P = a*b exactly (gated digit products), 3-digit check, F_i = [g_i, AND(g_i, onehot(P digit))].
  4. write entering block L: h' = (h - gate(h, G)) + F @ Wbank_L (big-M gate, exactly as latent_write/implant.py).

Disclosures: the window looks ahead (the slot 4 tokens before `)+` sees `)+` and the port value read there): non-causal
within the prefilled prompt, as latent_write. The probes and the writer bank are fitted (closed-form ridge); the circuit
is compiled. The snap (argmax + margin) is a torch op.
"""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as Fn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from micromachines.hdl import Net, Lin, lsum, compile_net, ReLUNet
from implant import make_reader, reader_ids, BIGM

KF = 4                        # token window: offsets -KP..+4 around each position, KP = kmax - 1
KMIN, KMAX = 4, 9             # ` (` sits 4..kmax tokens before `)+` (default 3..8 tokens inside the parentheses)
KP = KMAX - 1
NSLOT, NP = 4, 3              # slots = the 4 tokens before `)+`; P has 3 digits
BLK = 1 + 10 * NP             # per-slot feature block [g, onehot(P digits)], as latent_write
NL = 33                       # port features per position: 30 one-hots (a tens, a units, b) + 3 valid flags
LOFFS = range(0, 5)           # port window: offsets 0..+4
POLICIES = ("T", "L", "TL", "TLagree")


class PortSpec:
    TEXT = {**{str(d): [str(d)] for d in range(10)},
            "OP": [" (", "("], "TI": ["*"], "TX": ["*s", "*n", "*t"], "CP": [")+"]}
    SYMS = list(TEXT)
    SI = {s: i for i, s in enumerate(SYMS)}
    NS = len(SYMS)
    W = KP + 1 + KF                                   # default window width (kmax = 9)


def kf_of(nslot): return max(KF, nslot)
def win_width(kmax, nslot=NSLOT): return (kmax - 1) + 1 + kf_of(nslot)


def build_port_circuit(policy, read_off=0, kmax=KMAX, nslot=NSLOT, fill="all"):
    """nslot = 4: the shipped write (the 4 tokens before `)+`). nslot > 4 ("fill"): also every further token inside
    the parentheses, up to nslot tokens before `)+`; a slot beyond the 4th fires only if no ` (` lies between it and
    `)+` (it is inside the nearest span). Slots 1..4 behave exactly as with nslot = 4.
    fill = "all": every such token is written; "sym": only digit and `*`-tokens (numbers and operators left in the span
    compete with the written P; words are left alone)."""
    assert fill in ("all", "sym")
    assert policy in POLICIES and read_off in (0, -1) and kmax >= KMAX and NSLOT <= nslot <= kmax - 1
    sp = PortSpec; NS = sp.NS; KP = kmax - 1; kf = kf_of(nslot); base = win_width(kmax, nslot) * NS
    loffs = range(0, nslot + 1)
    net = Net(base + len(loffs) * NL); A = net.AND
    s = lambda o, ch: net.inp((o + KP) * NS + sp.SI[ch]) if -KP <= o <= kf else Lin()
    lat = lambda o, j: net.inp(base + (o - loffs[0]) * NL + j)
    D = lambda o: lsum(s(o, str(d)) for d in range(10))
    OR = lambda xs: net.clip01(lsum(xs))
    outs, dbg_P, dbg_a, dbg_b, sumg = [], Lin(), Lin(), Lin(), Lin()
    for i in range(1, nslot + 1):
        c = nslot + 1 - i                                            # offset of `)+` from this slot
        trig = A(s(c, "CP"), OR(s(c - k, "OP") for k in range(KMIN, kmax + 1)),
                 OR(s(c - j, "TI") + s(c - j, "TX") for j in range(1, kmax)))
        if c > NSLOT:                                                # fill slot: inside the nearest span
            trig = A(trig, 1 - OR(s(o, "OP") for o in range(0, c)))
            if fill == "sym": trig = A(trig, OR([D(0), s(0, "TI"), s(0, "TX")]))
        a_tok = A(s(c - 5, "OP"), D(c - 4), D(c - 3), OR([s(c - 2, "TI"), s(c - 2, "TX")]))
        b_tok = A(s(c - 2, "TI"), D(c - 1))
        lo = c + read_off
        Lt, Lu, Lb = ([lat(lo, 10 * g + d) for d in range(10)] for g in range(3))
        va, vb = A(lat(lo, 30), lat(lo, 31)), lat(lo, 32)
        Tt = [s(c - 4, str(d)) for d in range(10)]; Tu = [s(c - 3, str(d)) for d in range(10)]; Tb = [s(c - 1, str(d)) for d in range(10)]
        if policy == "T":
            ok_a, ok_b = a_tok, b_tok
            at = [A(a_tok, x) for x in Tt]; au = [A(a_tok, x) for x in Tu]; bd = [A(b_tok, x) for x in Tb]
        elif policy == "L":
            ok_a, ok_b, at, au, bd = va, vb, Lt, Lu, Lb
        else:
            at = [A(a_tok, x) + A(1 - a_tok, y) for x, y in zip(Tt, Lt)]
            au = [A(a_tok, x) + A(1 - a_tok, y) for x, y in zip(Tu, Lu)]
            bd = [A(b_tok, x) + A(1 - b_tok, y) for x, y in zip(Tb, Lb)]
            if policy == "TL":
                ok_a = OR([a_tok, va]); ok_b = OR([b_tok, vb])
            else:                                                     # TLagree
                agree_a = A(lsum(A(x, y) for x, y in zip(Tt, Lt)), lsum(A(x, y) for x, y in zip(Tu, Lu)))
                agree_b = lsum(A(x, y) for x, y in zip(Tb, Lb))
                ok_a = A(a_tok, va, agree_a) + A(1 - a_tok, va)
                ok_b = A(b_tok, vb, agree_b) + A(1 - b_tok, vb)
        a = lsum(10 * d * at[d] + d * au[d] for d in range(10))       # 0..99 (one-hot digits)
        P = lsum(v * net.relu(a - 100 * (1 - bd[v])) for v in range(1, 10))
        Rd, rem = {}, P
        for k in (2, 1):
            dk = lsum(net.ge(rem, j * 10 ** k) for j in range(1, 10)); Rd[k] = dk; rem = rem - 10 ** k * dk
        Rd[0] = rem
        g = A(trig, ok_a, ok_b, net.ge(P, 100), 1 - net.ge(P, 1000))
        outs.append(g)
        for q in range(NP):
            for d in range(10): outs.append(A(g, net.eq(Rd[NP - 1 - q], d)))
        dbg_P = dbg_P + net.relu(P - 1000 * (1 - g)); dbg_a = dbg_a + net.relu(a - 100 * (1 - g))
        dbg_b = dbg_b + lsum(v * A(g, bd[v]) for v in range(1, 10)); sumg = sumg + g
    return compile_net(net, outs + [dbg_P, sumg, dbg_a, dbg_b])


# ------------------------------------------------------------------ probes (fitted, closed form)
def fit_probe(X, Y, lams=(1e-1, 1e0, 1e1, 1e2, 1e3), val_frac=0.2, dev="cuda"):
    """Ridge from standardized h to the 30 digit one-hots (+ bias), lambda picked on a held-out split by per-digit
    accuracy, refitted on all rows. Returns W [D, 30], b [30] acting on raw h, and the validation accuracies."""
    X = X.double().to(dev); Y = Y.double().to(dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=dev, dtype=X.dtype)], 1)
    nv = int(len(Z) * val_frac); tr, va = slice(nv, None), slice(0, nv)

    def solve(Zt, Yt, lam):
        I = torch.eye(Zt.shape[1], device=dev, dtype=Zt.dtype); I[-1, -1] = 0
        return torch.linalg.solve(Zt.T @ Zt + lam * I, Zt.T @ Yt)

    def acc(B, Zv, Yv):
        z = Zv @ B
        return [(z[:, 10 * g:10 * g + 10].argmax(1) == Yv[:, 10 * g:10 * g + 10].argmax(1)).double().mean().item() for g in range(3)]

    scores = {lam: acc(solve(Z[tr], Y[tr], lam), Z[va], Y[va]) for lam in lams}
    best = max(lams, key=lambda l: sum(scores[l]))
    B = solve(Z, Y, best)
    W = (B[:-1] / sd[:, None]).float(); b = (B[-1] - (mu / sd) @ B[:-1]).float()
    return {"W": W.cpu(), "b": b.cpu(), "lam": best, "val_acc": scores[best], "val_by_lam": {str(k): v for k, v in scores.items()}}


def digit_targets(abs_):
    Y = torch.zeros(len(abs_), 30)
    for r, (a, b) in enumerate(abs_):
        Y[r, a // 10] = 1; Y[r, 10 + a % 10] = 1; Y[r, 20 + b] = 1
    return Y


def snap(z, tau):
    """z [..., 30] -> [..., 33]: argmax one-hot per digit group + valid flag (top1 - top2 >= tau) per group."""
    outs, vals = [], []
    for g in range(3):
        zg = z[..., 10 * g:10 * g + 10]
        outs.append(Fn.one_hot(zg.argmax(-1), 10).to(z.dtype))
        t2 = zg.topk(2, dim=-1).values
        vals.append(((t2[..., 0] - t2[..., 1]) >= tau).to(z.dtype)[..., None])
    return torch.cat(outs + vals, -1)


SHUF = torch.tensor([0, 2, 1, 3, 4, 5, 6, 7, 8, 9] +                    # a tens: 1 <-> 2
                    [10 + (d + 3) % 10 for d in range(10)] +            # a units: d -> d+3 mod 10
                    [20 + d for d in range(3)] + [20 + 3 + (d - 3 + 2) % 7 for d in range(3, 10)])   # b: 3..9 shifted by 2
SHUF_INV = torch.argsort(SHUF)   # set_probe(perm=SHUF_INV) makes the port read digit d as SHUF[d] (W[:, perm]: class j <- old class perm[j])


def shuf_value(a, b):
    """The value the L-shuf arm computes when the probe reads (a, b) correctly."""
    m = SHUF.tolist()
    at, au, bb = m[a // 10], m[10 + a % 10] - 10, m[20 + b] - 20
    return (10 * at + au) * bb


class PortImplant(nn.Module):
    """policy in POLICIES; probe = {'W','b'} for block R; perm = class permutation of the probe outputs (L-shuf)."""

    def __init__(self, model, tok, Wbank, probe, policy, R, read_off=0, tau=0.0, perm=None, kmax=KMAX, nslot=NSLOT, fill="all"):
        super().__init__()
        dev = model.device; sp = PortSpec
        Wr, br = make_reader(model.get_input_embeddings().weight.detach(), reader_ids(tok, sp), sp.SYMS)
        self.register_buffer("Wr", Wr.float()); self.register_buffer("br", br.float())
        self.net = ReLUNet(build_port_circuit(policy, read_off, kmax, nslot, fill)).to(dev)
        self.KP, self.W, self.kf, self.nslot = kmax - 1, win_width(kmax, nslot), kf_of(nslot), nslot
        self.loffs = range(0, nslot + 1)
        self.Wbank = {l: w.to(dev).float() for l, w in Wbank.items()}
        self.set_probe(probe, perm); self.R, self.tau, self.policy = R, tau, policy
        self.NF = nslot * BLK; self.L = None; self.handles = []
        assert all(w.shape[0] == self.NF for w in self.Wbank.values()), "writer bank rows must be nslot * BLK"
        self.override = None; self.capture = None
        self.reset()

    def set_probe(self, probe, perm=None):
        W, b = probe["W"].float(), probe["b"].float()
        if perm is not None: W, b = W[:, perm], b[perm]
        self.pW, self.pb = W.to(self.Wr.device), b.to(self.Wr.device)

    def reset(self):
        self.hist = None; self.win = None; self.latf = None; self.last = None; self.maxabs = 0.0

    def attach(self, model, L):
        assert self.R <= L
        self.detach_(); self.L = L
        hs = [model.get_input_embeddings().register_forward_hook(self._emb)]
        if self.R < L: hs.append(model.model.layers[self.R].register_forward_pre_hook(self._read, with_kwargs=True))
        hs.append(model.model.layers[L].register_forward_pre_hook(self._write, with_kwargs=True))
        self.handles = hs
        return self

    def detach_(self):
        for h in self.handles: h.remove()
        self.handles = []

    @torch.no_grad()
    def _emb(self, mod, args, out):
        sym = torch.clamp(Fn.linear(out.float(), self.Wr, self.br), 0, 1)
        B, T, NS = sym.shape
        KP = self.KP
        if self.hist is None: self.hist = sym.new_zeros(B, KP, NS)
        allx = torch.cat([self.hist, sym, sym.new_zeros(B, self.kf, NS)], 1)
        self.win = allx.unfold(1, self.W, 1).permute(0, 1, 3, 2).reshape(B, T, self.W * NS)
        self.hist = torch.cat([self.hist, sym], 1)[:, -KP:]

    @torch.no_grad()
    def _port(self, h):
        z = h.float() @ self.pW + self.pb
        self.latf = snap(z, self.tau)                                         # [B, T, 33]

    @torch.no_grad()
    def _read(self, mod, args, kwargs):
        self._port(args[0] if args else kwargs["hidden_states"])

    @torch.no_grad()
    def _write(self, mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if self.R == self.L: self._port(h)
        B, T, _ = h.shape
        lo = self.loffs
        lp = torch.cat([self.latf, self.latf.new_zeros(B, lo[-1], NL)], 1)    # offsets beyond the chunk read as 0
        lwin = lp.unfold(1, len(lo), 1).permute(0, 1, 3, 2).reshape(B, T, len(lo) * NL)
        o = self.net(torch.cat([self.win, lwin], -1))
        F, G, dbg = o[..., :self.NF], o[..., self.NF + 1:self.NF + 2], o[..., self.NF:]
        if self.override is not None: F = self.override(F, G, dbg)
        self.last = (F, G, dbg)
        hf = h.float()
        self.maxabs = max(self.maxabs, hf.abs().max().item())                 # CHECK ONLY (big-M margin)
        off = BIGM * (1 - G)
        gh = Fn.relu(hf - off) - Fn.relu(-hf - off)
        out = ((hf - gh) + F @ self.Wbank[self.L]).to(h.dtype)
        if self.capture is not None: self.capture.append((h.detach().clone(), out.detach().clone()))
        if args: return (out,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = out; return args, kwargs


# ------------------------------------------------------------------ Python reference of the mux (CHECK ONLY)
def ref_spans(tok_strs, lat_rows, policy, read_off=0, kmax=KMAX, nslot=NSLOT, fill="all"):
    """For one prompt (unpadded token strings) and the port features lat_rows [T, 33] (from the implant), return
    {slot position: (i, P, a, b)} for every slot the circuit should fire on, by the same rules in plain Python."""
    TEXT = PortSpec.TEXT; out = {}
    isd = lambda t: len(t) == 1 and t.isdigit()
    for cp, t in enumerate(tok_strs):
        if t not in TEXT["CP"]: continue
        ops = [cp - k for k in range(KMIN, kmax + 1) if cp - k >= 0 and tok_strs[cp - k] in TEXT["OP"]]
        tis = [cp - j for j in range(1, kmax) if cp - j >= 0 and tok_strs[cp - j] in TEXT["TI"] + TEXT["TX"]]
        if not ops or not tis: continue
        at = lambda k: tok_strs[cp - k] if cp - k >= 0 else ""
        a_tok = at(5) in TEXT["OP"] and isd(at(4)) and isd(at(3)) and at(2) in TEXT["TI"] + TEXT["TX"]
        b_tok = at(2) in TEXT["TI"] and isd(at(1))
        for i in range(1, nslot + 1):
            s = cp - nslot - 1 + i
            if s < 0: continue
            if cp - s > NSLOT and any(tok_strs[x] in TEXT["OP"] for x in range(s, cp)): continue
            if cp - s > NSLOT and fill == "sym" and not (isd(tok_strs[s]) or tok_strs[s] in TEXT["TI"] + TEXT["TX"]): continue
            lr = lat_rows[cp + read_off]
            la = 10 * int(lr[0:10].argmax()) + int(lr[10:20].argmax()); lb = int(lr[20:30].argmax())
            va, vb = bool(lr[30] > 0.5 and lr[31] > 0.5), bool(lr[32] > 0.5)
            ta = int(at(4) + at(3)) if a_tok else None; tb = int(at(1)) if b_tok else None
            if policy == "T": ok_a, ok_b, a, b = a_tok, b_tok, ta, tb
            elif policy == "L": ok_a, ok_b, a, b = va, vb, la, lb
            else:
                a = ta if a_tok else la; b = tb if b_tok else lb
                if policy == "TL": ok_a, ok_b = a_tok or va, b_tok or vb
                else: ok_a = va and (not a_tok or ta == la); ok_b = vb and (not b_tok or tb == lb)
            if ok_a and ok_b and 100 <= a * b <= 999: out[s] = (i, a * b, a, b)
    return out
