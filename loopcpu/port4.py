"""Step 4: the universal implant with a latent port. Token reader + hidden-state probes -> mux -> looping CPU -> writer.

Spans are found by their shape, not by a fixed token pattern: at every `)+` (cp), the nearest ` (` at cp - m - 1
(m = 1..MMAX4 inner tokens, no `)+` among them, so spans never overlap and G <= 1) opens a span, and its first inner
token picks the family:
  sum   `sum`, ` `, `1`, ` to`, then the operand              (m >= 5)
  fib   `fib`, then the operand                                (m >= 2)
  gcd   `gcd`, then x and y                                    (m >= 2)
  mul   any other first token, with a `*` or `*`-merged token (`*s`, `*L`, ...: all 60 in the Qwen3 vocabulary, each
        its own reader symbol) at inner position 1..m-1
Per operand, a token flag says whether it is written literally at its place:
  sum x  ` `, d (, d) are the last inner tokens and m = 6 / 7;        fib x  ` `, d (, d) and m = 3 / 4
  gcd x  ` `, d (, d), then a non-digit;   gcd y  ` `, d (, d) at the end
  mul a  d (, d), then the `*` token;      mul b  `*`, d (, d) at the end
The latent port: one ridge probe per operand digit (x tens, x units, y tens, y units: 40 logits) on h_R, snapped to
one-hots (argmax) with a valid flag per digit (top1 - top2 >= tau). Read position (mode):
  single   at the `)+` token entering block R (R <= L), in the same prefill as the write (as step 2)
  two      at the last prompt token entering block R of a first, unmodified prefill (any R); the write happens in a
           second pass and the value goes to the query span (the row's last span) only: read late, write early
Mux (compiled, per operand, as step 2): T tokens only; L port only; TL token if literal, else port; TLagree as TL, but
a literal operand also needs the port to be valid and agree. y is masked to 0 for sum / fib. Then the step-3c
pipeline: exact load map -> CPU loop (budget; timeout = silent) -> out net -> slot net over the m inner tokens ->
big-M gated write at block L with the variable-width writer bank (vwriter.py with mmax = MMAX4).

Compiled (hdl, exact): reader, mux, CPU step, out net, slot net. Torch ops: probe matmul, argmax / margin snap, the
loop, gathers. Fitted (closed-form ridge, frozen host): probes and writer bank.
Disclosures: single mode reads at `)+` and writes the span before it in the same prefill (non-causal lookahead within
the prompt, as latent_write); two mode costs a second prefill. Both only on the prompt (prefill).
"""
import os, sys, re
import torch, torch.nn as nn, torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "latent_write"))
from micromachines.hdl import Net, Lin, lsum, compile_net, ReLUNet
import progreader as pr
from cpu import CPU, CPUSpec

MMAX4 = 16
KP4 = MMAX4 + 1
POLICIES = ("T", "L", "TL", "TLagree")
NG = 4                                         # probe digit groups: x tens, x units, y tens, y units
NLAT = 10 * NG + NG                            # snapped port features: one-hots + valid flags
BASE_SYMS = [str(d) for d in range(10)] + ["OP", "CP", "TI", "SUM", "FIB", "GCD", "SP", "TO"]
BASE_TEXT = {**{str(d): str(d) for d in range(10)}, "OP": " (", "CP": ")+", "TI": "*", "SUM": "sum", "FIB": "fib",
             "GCD": "gcd", "SP": " ", "TO": " to"}
KW = ("SUM", "FIB", "GCD")


class Spec4:
    """Reader symbols: BASE_SYMS, then one symbol per `*`-merged token (TX0..). tx = the merged tokens' strings."""
    def __init__(self, tx):
        self.tx = list(tx)
        self.SYMS = BASE_SYMS + [f"TX{i}" for i in range(len(self.tx))]
        self.SI = {s: i for i, s in enumerate(self.SYMS)}; self.NS = len(self.SYMS)
        self.text = {**BASE_TEXT, **{f"TX{i}": t for i, t in enumerate(self.tx)}}

    @staticmethod
    def from_tok(tok):
        V = tok.get_vocab()
        tx = sorted({tok.convert_tokens_to_string([k]) for k in V if re.fullmatch(r"\*[A-Za-z]+", tok.convert_tokens_to_string([k]))})
        return Spec4(tx)

    def ids(self, tok):
        out = {}
        for s in self.SYMS:
            t = tok(self.text[s], add_special_tokens=False).input_ids
            assert len(t) == 1, (s, self.text[s], t)
            out[s] = t[0]
        return out

    def sym_of(self, toks):
        """Symbol flags of token strings (CHECK ONLY: the implant reads them from the embeddings)."""
        inv = {t: s for s, t in self.text.items()}
        x = torch.zeros(len(toks), self.NS)
        for j, t in enumerate(toks):
            if t in inv: x[j, self.SI[inv[t]]] = 1
        return x


def r4_len(mmax): return 1 + 4 + mmax + 6           # trig, fam(4), m one-hot, [tokx, xu, xt, toky, yu, yt]


def build_reader4(sp, mmax=MMAX4):
    KP = mmax + 1; NS = sp.NS
    net = Net((KP + 1) * NS); A = net.AND
    s = lambda o, ch: net.inp((o + KP) * NS + sp.SI[ch])
    OR = lambda xs: net.clip01(lsum(xs))
    D = lambda o: lsum(s(o, str(d)) for d in range(10))
    V = lambda o: lsum(d * s(o, str(d)) for d in range(1, 10))
    STAR = lambda o: s(o, "TI") + lsum(s(o, f"TX{i}") for i in range(len(sp.tx)))
    trig, fam, mo = Lin(), {f: Lin() for f in pr.FAMS}, {}
    tokx, xu, xt, toky, yu, yt = Lin(), Lin(), Lin(), Lin(), Lin(), Lin()
    for m in range(1, mmax + 1):
        e = lambda j: -m + j                                              # offset of inner element j (0..m-1)
        base = A(s(0, "CP"), s(-m - 1, "OP"), 1 - OR([s(-j, "OP") + s(-j, "CP") for j in range(1, m + 1)]))   # no ` (` / `)+` inside
        g = {}
        if m >= 5: g["sum"] = A(base, s(e(0), "SUM"), s(e(1), "SP"), s(e(2), "1"), s(e(3), "TO"))
        if m >= 2:
            g["fib"] = A(base, s(e(0), "FIB")); g["gcd"] = A(base, s(e(0), "GCD"))
            g["mul"] = A(base, 1 - OR([s(e(0), k) for k in KW]), OR([STAR(e(j)) for j in range(1, m)]))
        mo[m] = lsum(g.values()) if g else Lin()
        for f, gf in g.items():
            trig = trig + gf; fam[f] = fam[f] + gf
        lits_x, lits_y = [], []                                           # (flag, [tens offset or None, units offset])
        if "sum" in g:
            if m == 6: lits_x.append((A(g["sum"], s(e(4), "SP"), D(e(5))), (None, e(5))))
            if m == 7: lits_x.append((A(g["sum"], s(e(4), "SP"), D(e(5)), D(e(6))), (e(5), e(6))))
        if "fib" in g:
            if m == 3: lits_x.append((A(g["fib"], s(e(1), "SP"), D(e(2))), (None, e(2))))
            if m == 4: lits_x.append((A(g["fib"], s(e(1), "SP"), D(e(2)), D(e(3))), (e(2), e(3))))
        if "gcd" in g:
            if m >= 4: lits_x.append((A(g["gcd"], s(e(1), "SP"), D(e(2)), 1 - D(e(3))), (None, e(2))))
            if m >= 5: lits_x.append((A(g["gcd"], s(e(1), "SP"), D(e(2)), D(e(3)), 1 - D(e(4))), (e(2), e(3))))
            if m >= 4: lits_y.append((A(g["gcd"], s(e(m - 2), "SP"), D(e(m - 1))), (None, e(m - 1))))
            if m >= 5: lits_y.append((A(g["gcd"], s(e(m - 3), "SP"), D(e(m - 2)), D(e(m - 1))), (e(m - 2), e(m - 1))))
        if "mul" in g:
            if m >= 3: lits_x.append((A(g["mul"], D(e(0)), STAR(e(1))), (None, e(0))))
            if m >= 4: lits_x.append((A(g["mul"], D(e(0)), D(e(1)), STAR(e(2))), (e(0), e(1))))
            if m >= 3: lits_y.append((A(g["mul"], s(e(m - 2), "TI"), D(e(m - 1))), (None, e(m - 1))))
            if m >= 4: lits_y.append((A(g["mul"], s(e(m - 3), "TI"), D(e(m - 2)), D(e(m - 1))), (e(m - 2), e(m - 1))))
        for fl, (ot, ou) in lits_x:
            tokx = tokx + fl; xu = xu + net.sel(V(ou), fl)
            if ot is not None: xt = xt + net.sel(V(ot), fl)
        for fl, (ot, ou) in lits_y:
            toky = toky + fl; yu = yu + net.sel(V(ou), fl)
            if ot is not None: yt = yt + net.sel(V(ot), fl)
    outs = [trig] + [fam[f] for f in pr.FAMS] + [mo[m] for m in range(1, mmax + 1)] + [tokx, xu, xt, toky, yu, yt]
    return compile_net(net, outs)


def build_mux4(policy, mmax=MMAX4):
    """[reader4 outs (r4_len), port features (NLAT)] -> step-3c reader format [ok, fam(4)*ok, xu, xt, yu, yt, m*ok]."""
    assert policy in POLICIES
    nr = r4_len(mmax)
    net = Net(nr + NLAT); A = net.AND
    r = lambda j: net.inp(j); l = lambda j: net.inp(nr + j)
    OR = lambda xs: net.clip01(lsum(xs))
    trig = r(0); fam = [r(1 + i) for i in range(4)]; mo = [r(5 + k) for k in range(mmax)]
    tk = {"x": r(5 + mmax), "y": r(5 + mmax + 3)}
    tv = {"x": (r(5 + mmax + 2), r(5 + mmax + 1)), "y": (r(5 + mmax + 5), r(5 + mmax + 4))}       # (tens, units)
    oh = lambda g, d: l(10 * g + d)
    LV = lambda g: lsum(d * oh(g, d) for d in range(1, 10))
    lv = {"x": (LV(0), LV(1)), "y": (LV(2), LV(3))}
    valid = {"x": A(l(40), l(41)), "y": A(l(42), l(43))}
    eqw = lambda a, b: A(net.ge(a - b, 0), net.ge(b - a, 0))
    val, ok = {}, {}
    for o in ("x", "y"):
        (tt, tu), (lt, lu) = tv[o], lv[o]
        if policy == "T": ok[o] = tk[o]; val[o] = (tt, tu)
        elif policy == "L": ok[o] = valid[o]; val[o] = (lt, lu)
        else:
            val[o] = (tt + net.sel(lt, 1 - tk[o]), tu + net.sel(lu, 1 - tk[o]))
            if policy == "TL": ok[o] = OR([tk[o], valid[o]])
            else: ok[o] = A(valid[o], OR([1 - tk[o], A(eqw(tt, lt), eqw(tu, lu))]))
    need_y = fam[0] + fam[3]                                              # mul, gcd
    okk = A(trig, ok["x"], OR([ok["y"], 1 - need_y]))
    yt, yu = net.sel(val["y"][0], need_y), net.sel(val["y"][1], need_y)
    outs = ([okk] + [A(f, okk) for f in fam] +
            [net.sel(val["x"][1], okk), net.sel(val["x"][0], okk), net.sel(yu, okk), net.sel(yt, okk)] + [A(x, okk) for x in mo])
    return compile_net(net, outs)


# ------------------------------------------------------------------ probes (fitted, closed form) and snap
def digit_targets4(items):
    Y = torch.zeros(len(items), 10 * NG)
    for i, it in enumerate(items):
        x, y = it["x"], it["y"] if it["f"] in ("mul", "gcd") else 0
        for g, d in enumerate((x // 10, x % 10, y // 10, y % 10)): Y[i, 10 * g + d] = 1
    return Y


def fit_probe4(X, Y, lams=(1e-1, 1e0, 1e1, 1e2, 1e3), val_frac=0.2, dev="cuda"):
    """Ridge from standardized h to the 40 digit one-hots (+ bias); lambda by held-out per-digit accuracy, refit on all."""
    X = X.double().to(dev); Y = Y.double().to(dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=dev, dtype=X.dtype)], 1)
    nv = int(len(Z) * val_frac); tr, va = slice(nv, None), slice(0, nv)

    def solve(Zt, Yt, lam):
        I = torch.eye(Zt.shape[1], device=dev, dtype=Zt.dtype); I[-1, -1] = 0
        return torch.linalg.solve(Zt.T @ Zt + lam * I, Zt.T @ Yt)

    def acc(B, Zv, Yv):
        z = Zv @ B
        return [(z[:, 10 * g:10 * g + 10].argmax(1) == Yv[:, 10 * g:10 * g + 10].argmax(1)).double().mean().item() for g in range(NG)]

    scores = {lam: acc(solve(Z[tr], Y[tr], lam), Z[va], Y[va]) for lam in lams}
    best = max(lams, key=lambda l: sum(scores[l]))
    B = solve(Z, Y, best)
    W = (B[:-1] / sd[:, None]).float(); b = (B[-1] - (mu / sd) @ B[:-1]).float()
    mode = Y.mean(0).view(NG, 10).argmax(1).tolist()                     # the L-mean control's constant digits
    return {"W": W.cpu(), "b": b.cpu(), "lam": best, "val_acc": scores[best], "mode": mode}


def snap4(z, tau):
    outs, vals = [], []
    for g in range(NG):
        zg = z[..., 10 * g:10 * g + 10]
        outs.append(Fn.one_hot(zg.argmax(-1), 10).to(z.dtype))
        t2 = zg.topk(2, dim=-1).values
        vals.append(((t2[..., 0] - t2[..., 1]) >= tau).to(z.dtype)[..., None])
    return torch.cat(outs + vals, -1)


PERM = [[0, 2, 1, 4, 3, 6, 5, 8, 7, 9], [(d + 3) % 10 for d in range(10)],
        [0, 2, 1, 4, 3, 6, 5, 8, 7, 9], [(d + 7) % 10 for d in range(10)]]     # digit d -> PERM[g][d] (corrupt control)


def corrupt_vals(x, y):
    """The operands the corrupt control loads when the probe reads (x, y) correctly."""
    t = lambda v, g0: 10 * PERM[g0][v // 10] + PERM[g0 + 1][v % 10]
    return t(x, 0), t(y, 2)


def control(lat, kind, probe=None):
    """Controls on snapped port features [..., NLAT] (valid flags kept, so the fire pattern is unchanged):
    corrupt  digit classes permuted (a fixed wrong value per true value)
    mean     every digit replaced by the fit set's most frequent digit (no information)
    shuffle  port rows rolled by one along the batch (another item's value)."""
    if kind is None: return lat
    out = lat.clone()
    if kind == "corrupt":
        for g in range(NG):
            inv = [0] * 10
            for d in range(10): inv[PERM[g][d]] = d
            out[..., 10 * g:10 * g + 10] = lat[..., [10 * g + inv[j] for j in range(10)]]
    elif kind == "mean":
        for g in range(NG):
            out[..., 10 * g:10 * g + 10] = 0; out[..., 10 * g + probe["mode"][g]] = 1
    elif kind == "shuffle":
        out[..., :10 * NG] = lat[..., :10 * NG].roll(1, dims=0)
    else: raise ValueError(kind)
    return out


# ------------------------------------------------------------------ compiled pipeline
class Core4(nn.Module):
    def __init__(self, sp, policy, budget=1024, mmax=MMAX4, dev="cpu"):
        super().__init__()
        self.cpu = CPU(dev=dev); csp = self.cpu.sp; self.csp = csp; self.mmax = mmax
        self.reader = ReLUNet(build_reader4(sp, mmax)).to(dev)
        self.mux = ReLUNet(build_mux4(policy, mmax)).to(dev)
        self.out = ReLUNet(pr.build_out(csp)).to(dev)
        self.slot = ReLUNet(pr.build_slot(mmax)).to(dev)
        M, c0 = pr.load_map(csp, mmax)
        self.register_buffer("M", M.to(dev)); self.register_buffer("c0", c0.to(dev))
        self.budget = budget; self.calls = []; self.abst = []

    @torch.no_grad()
    def forward(self, sym, hist, lat=None, ext=None):
        """sym [B, T, NS] (+ hist [B, KP4, NS]); lat [B, T, NLAT] per position (single mode), or ext [B, NLAT]: placed
        at each row's last span (two mode); neither: the port reads nothing (valid = 0)."""
        B, T, NS = sym.shape; KP = self.mmax + 1; mm = self.mmax
        allx = torch.cat([hist, sym], 1)
        win = allx.unfold(1, KP + 1, 1).permute(0, 1, 3, 2).reshape(B, T, (KP + 1) * NS)
        rd = self.reader(win)
        if lat is None:
            lat = rd.new_zeros(B, T, NLAT)
            if ext is not None:
                trig = rd[..., 0] > 0.5
                last = (trig.float() * torch.arange(1, T + 1, device=rd.device)).argmax(1)
                rows = trig.any(1).nonzero(as_tuple=True)[0]
                lat[rows, last[rows]] = ext[rows].to(lat.dtype)
        mx = self.mux(torch.cat([rd, lat.to(rd.dtype)], -1))
        cpf = rd.new_zeros(B, T, pr.CPF)
        idx = (mx[..., 0] > 0.5).nonzero(as_tuple=False)
        if len(idx):
            r = mx[idx[:, 0], idx[:, 1]]
            x0 = r @ self.M + self.c0
            x, G, steps = self.cpu.run_var(x0, self.budget)
            csp = self.csp
            oin = torch.cat([r[:, 1:5], x[:, csp.HALT:csp.HALT + 1], x[:, csp.reg(0, 0):csp.reg(0, 0) + csp.NR * csp.ND]], -1)
            cpf[idx[:, 0], idx[:, 1]] = self.out(oin)
            fam = r[:, 1:5].argmax(-1)
            P = sum(self.cpu.reg_value(x, pr.OUTREG[f]) * (fam == fi).long() for fi, f in enumerate(pr.FAMS))
            xv = (r[:, 6] * 10 + r[:, 5]).long(); yv = (r[:, 8] * 10 + r[:, 7]).long()
            tk = rd[idx[:, 0], idx[:, 1]]
            self.calls.append(torch.stack([idx[:, 0], idx[:, 1], fam, xv, yv, torch.where(G > 0.5, P, -1), steps,
                                           tk[:, 5 + mm].long(), tk[:, 5 + mm + 3].long()], -1).cpu())
        trig = (rd[..., 0] > 0.5) & ~(mx[..., 0] > 0.5)                       # spans found but not loaded (abstained)
        if trig.any():
            a = trig.nonzero(as_tuple=False); fa = rd[a[:, 0], a[:, 1], 1:5].argmax(-1)
            self.abst.append(torch.stack([a[:, 0], a[:, 1], fa], -1).cpu())
        si = torch.cat([cpf, mx[..., -mm:]], -1)
        si = torch.cat([si, si.new_zeros(B, mm, pr.CPF + mm)], 1)
        look = si[:, 1:].unfold(1, mm, 1)[:, :T].permute(0, 1, 3, 2).reshape(B, T, mm * (pr.CPF + mm))
        o = self.slot(look)
        return o[..., :-1], o[..., -1:]


CALL_COLS = ["row", "pos", "fam", "x", "y", "P", "steps", "tokx", "toky"]


class Implant4(nn.Module):
    """policy in POLICIES; probe {'W','b','mode'} for block R; mode 'single' (read at `)+` in the same pass) or 'two'
    (set .ext [B, NLAT] from a first pass before each generate; see two_pass_ext)."""

    def __init__(self, model, tok, sp, Wbank, probe, policy, R, mode="single", tau=0.0, budget=1024, mmax=MMAX4, ctrl=None):
        super().__init__()
        from implant import make_reader
        dev = model.device
        ids = sp.ids(tok)
        Wr, br = make_reader(model.get_input_embeddings().weight.detach(), ids, sp.SYMS)
        self.register_buffer("Wr", Wr.float()); self.register_buffer("br", br.float())
        self.core = Core4(sp, policy, budget, mmax, dev)
        self.Wbank = {l: w.to(dev).float() for l, w in Wbank.items()}
        self.NF = mmax * pr.FB; self.mmax = mmax
        assert all(w.shape[0] == self.NF for w in self.Wbank.values())
        self.probe = probe; self.pW = probe["W"].to(dev).float() if probe else None; self.pb = probe["b"].to(dev).float() if probe else None
        self.R, self.mode, self.tau, self.ctrl, self.policy = R, mode, tau, ctrl, policy
        self.handles = []; self.L = None; self.ext = None
        self.reset()

    def reset(self):
        self.hist = None; self.lat = None; self.last = None; self.maxabs = 0.0; self.ncall = 0
        self.core.calls = []; self.core.abst = []

    def attach(self, model, L):
        assert self.mode == "two" or self.R <= L
        self.detach_(); self.L = L
        hs = [model.get_input_embeddings().register_forward_hook(self._emb)]
        if self.mode == "single" and self.policy != "T" and self.R < L:
            hs.append(model.model.layers[self.R].register_forward_pre_hook(self._read, with_kwargs=True))
        hs.append(model.model.layers[L].register_forward_pre_hook(self._write, with_kwargs=True))
        self.handles = hs
        return self

    def detach_(self):
        for h in self.handles: h.remove()
        self.handles = []

    @torch.no_grad()
    def _emb(self, mod, args, out):
        sym = torch.clamp(Fn.linear(out.float(), self.Wr, self.br), 0, 1)
        if self.hist is None: self.hist = sym.new_zeros(sym.shape[0], self.mmax + 1, sym.shape[2])
        self.sym = sym; self._h0 = self.hist
        self.hist = torch.cat([self.hist, sym], 1)[:, -(self.mmax + 1):]

    def snap(self, h):
        return control(snap4(h.float() @ self.pW + self.pb, self.tau), self.ctrl, self.probe)

    @torch.no_grad()
    def _read(self, mod, args, kwargs):
        self.lat = self.snap(args[0] if args else kwargs["hidden_states"])

    @torch.no_grad()
    def _write(self, mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        lat = ext = None
        if self.policy != "T":
            if self.mode == "single":
                lat = self.snap(h) if self.R == self.L else self.lat
            elif self.ncall == 0:
                ext = self.ext
        F, G = self.core(self.sym, self._h0, lat=lat, ext=ext)
        self.ncall += 1
        self.last = (F, G)
        hf = h.float(); self.maxabs = max(self.maxabs, hf.abs().max().item())       # CHECK ONLY (big-M margin)
        from implant import BIGM
        off = BIGM * (1 - G)
        gh = Fn.relu(hf - off) - Fn.relu(-hf - off)
        out = ((hf - gh) + F @ self.Wbank[self.L]).to(h.dtype)
        if args: return (out,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = out; return args, kwargs

    @property
    def calls(self):
        return torch.cat(self.core.calls) if self.core.calls else torch.zeros(0, len(CALL_COLS), dtype=torch.long)

    @property
    def abstained(self):
        return torch.cat(self.core.abst) if self.core.abst else torch.zeros(0, 3, dtype=torch.long)


@torch.no_grad()
def two_pass_ext(model, enc, R, probe, tau, ctrl=None):
    """First pass (unmodified host): port features read at the last prompt token entering block R."""
    hs = model.model(**enc, output_hidden_states=True).hidden_states
    z = hs[R][:, -1].float() @ probe["W"].to(hs[R].device).float() + probe["b"].to(hs[R].device).float()
    return control(snap4(z, tau), ctrl, probe)


# ------------------------------------------------------------------ Python reference (CHECK ONLY)
def ref_parse4(toks, tx, mmax=MMAX4):
    """{cp: dict(f, m, tokx, x, toky, y)} for every `)+` whose nearest ` (` opens a span of a family (x / y: the literal
    values, None when the operand is not literal)."""
    isd = lambda t: len(t) == 1 and t.isdigit()
    star = lambda t: t == "*" or t in tx
    out = {}
    for cp, t in enumerate(toks):
        if t != ")+": continue
        op = next((j for j in range(cp - 1, -1, -1) if toks[j] == " ("), None)
        if op is None: continue
        m = cp - op - 1
        if not 1 <= m <= mmax: continue
        el = toks[op + 1:cp]
        if ")+" in el: continue                                         # spans never nest or overlap
        f = None
        if m >= 5 and el[:4] == ["sum", " ", "1", " to"]: f = "sum"
        elif m >= 2 and el[0] == "fib": f = "fib"
        elif m >= 2 and el[0] == "gcd": f = "gcd"
        elif m >= 2 and el[0] not in ("sum", "fib", "gcd") and any(star(u) for u in el[1:]): f = "mul"
        if f is None: continue
        x = y = None
        if f == "sum":
            if m == 6 and el[4] == " " and isd(el[5]): x = int(el[5])
            if m == 7 and el[4] == " " and isd(el[5]) and isd(el[6]): x = int(el[5] + el[6])
        elif f == "fib":
            if m == 3 and el[1] == " " and isd(el[2]): x = int(el[2])
            if m == 4 and el[1] == " " and isd(el[2]) and isd(el[3]): x = int(el[2] + el[3])
        elif f == "gcd":
            if m >= 4 and el[1] == " " and isd(el[2]) and not isd(el[3]): x = int(el[2])
            if m >= 5 and el[1] == " " and isd(el[2]) and isd(el[3]) and not isd(el[4]): x = int(el[2] + el[3])
            if m >= 4 and el[m - 2] == " " and isd(el[m - 1]): y = int(el[m - 1])
            if m >= 5 and el[m - 3] == " " and isd(el[m - 2]) and isd(el[m - 1]): y = int(el[m - 2] + el[m - 1])
        else:
            if m >= 3 and isd(el[0]) and star(el[1]): x = int(el[0])
            if m >= 4 and isd(el[0]) and isd(el[1]) and star(el[2]): x = int(el[0] + el[1])
            if m >= 3 and el[m - 2] == "*" and isd(el[m - 1]): y = int(el[m - 1])
            if m >= 4 and el[m - 3] == "*" and isd(el[m - 2]) and isd(el[m - 1]): y = int(el[m - 2] + el[m - 1])
        out[cp] = dict(f=f, m=m, tokx=x is not None, x=x, toky=y is not None, y=y)
    return out


def ref_mux4(sp_, lat_row, policy):
    """sp_ = one ref_parse4 entry, lat_row [NLAT] -> (ok, x, y) the mux loads."""
    lat_row = [float(v) for v in lat_row]
    dg = [max(range(10), key=lambda d: lat_row[10 * g + d]) for g in range(NG)]
    lv = {"x": 10 * dg[0] + dg[1], "y": 10 * dg[2] + dg[3]}
    valid = {"x": lat_row[40] > 0.5 and lat_row[41] > 0.5, "y": lat_row[42] > 0.5 and lat_row[43] > 0.5}
    val, ok = {}, {}
    for o in ("x", "y"):
        tk, tv = sp_["tok" + o], sp_[o]
        if policy == "T": ok[o], val[o] = tk, (tv if tk else 0)
        elif policy == "L": ok[o], val[o] = valid[o], lv[o]
        else:
            val[o] = tv if tk else lv[o]
            ok[o] = (tk or valid[o]) if policy == "TL" else (valid[o] and (not tk or tv == lv[o]))
    need_y = sp_["f"] in ("mul", "gcd")
    okk = ok["x"] and (ok["y"] or not need_y)
    return okk, val["x"], (val["y"] if need_y else 0)


def ref_value4(f, x, y, budget):
    sp = CPUSpec()
    import cpu as cpumod
    regs = list(pr.CONST_REGS[f]); regs[0] += x; regs[1] += y
    pc, halt, steps, Rg = cpumod.ref_run(sp, pr.PROGS[f], regs, budget)
    return (Rg[pr.OUTREG[f]] if halt else None), steps
