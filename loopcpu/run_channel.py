"""Train the host (or an add-on) to write operand digits into a channel that a FIXED, hand-written port reads.

python loopcpu/run_channel.py --arm {newdim,newdim_lora,quiet_lora,random_lora} [--R 8] [--beta 1] [--Ls 8,12]
    -> $LC_OUT/channel_<arm>_R<R>_b<beta>_<model>_<split>.json (+ .pt with the trained parameters)
    --split dev (default) trains and scores the dev sets; --split test --load scores saved parameters on the test sets
    (tasks.transfer_sets / literal_sets): run it only for configurations fixed on dev (select_dev.py).

Channels (read at the operand token = the token before `)+`, entering block R; 30 logits = a tens, a units, b):
  newdim       a new 30-dim residual channel s. Blocks l < R write to it through new output rows on o_proj and
               down_proj (s += W_o^s attn_heads + W_d^s mlp_act); no host weight reads s, so the host's outputs are
               bit-identical (checked). The port reads s by identity. Trained: the new rows only (host frozen).
  newdim_lora  the same plus rank-r LoRA on q,k,v,o,gate,up,down of blocks l < R: the host may change how it computes.
  quiet_lora   no new parameters in the read path: LoRA on blocks l < R, port reads t * (h_R - mu) @ E with E = 30
               fixed directions of the quiet subspace (weakly read and quiet, as dark.py; t is one learned scalar).
  random_lora  as quiet_lora with E = 30 random orthonormal directions.
Loss: cross entropy per digit group at every `)+` span of the prompt + beta * KL(frozen host || trained host) on
next-token distributions (task prompts and host-sampled text). Train items: digits / words + world-knowledge, bound
and computed operands built from half the facts, names and things (tasks.transfer_fit_items); test: the other half
(tasks.transfer_sets), unseen numbers and new templates. Reports read accuracy, harm (held-out text KL, top-1 kept,
oracle "(P)+c" accuracy with the trained host) and end-to-end T+L with the trained channel as the port input.
"""
import os, sys, json, time, random, argparse, math
import torch, torch.nn as nn, torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from lwv1 import load, setup, fit_writers, parse_int, DEV
import tasks
from hreader import PortImplant, digit_targets, snap, NSLOT
from fillbank import fit_fill_bank

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=["newdim", "newdim_lora", "quiet_lora", "random_lora"])
ap.add_argument("--R", type=int, default=8); ap.add_argument("--L", type=int, default=8)
ap.add_argument("--rank", type=int, default=8); ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--n_base", type=int, default=3000)
ap.add_argument("--n_ext", type=int, default=3000); ap.add_argument("--kmax", type=int, default=16)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--filler", default=" the"); ap.add_argument("--load", action="store_true")
ap.add_argument("--writes", default="keep,fillmix,fillmix_sym"); ap.add_argument("--nslot_fill", type=int, default=15)
ap.add_argument("--Ls", default="", help="write layers for the end-to-end eval (default: --L); only L >= R are used")
ap.add_argument("--split", default="dev", choices=["dev", "test"])
args = ap.parse_args()
R, L, ARM = args.R, args.L, args.arm
LS = [l for l in (map(int, args.Ls.split(",")) if args.Ls else [L]) if l >= R]
assert args.split == "dev" or args.load, "the test split only scores saved parameters (--load), after selection on dev"
USE_LORA = ARM.endswith("_lora"); NEWDIM = ARM.startswith("newdim")
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out")); os.makedirs(OUTD, exist_ok=True)
STEM = os.path.join(OUTD, f"channel_{ARM}_R{R}_b{args.beta:g}_{TAG}")
OUT = f"{STEM}_{args.split}.json"; PT = f"{STEM}.pt"
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0); random.seed(0)

tok, model = load(); S = setup("muladd", "mid"); PRE = S["prefix"]
layers = model.model.layers; D = model.config.hidden_size
res = {"model": TAG, "arm": ARM, "args": vars(args)}
save = lambda: json.dump(res, open(OUT, "w"), indent=1)
def enc(ps): return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
def toks(p): return [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
def cp_positions(p): return [j for j, x in enumerate(toks(p)) if x == ")+"]


# ------------------------------------------------------------------ trainable parts
class LoRA:
    def __init__(self, rank, blocks):
        self.on = True; self.params = []; self.handles = []
        for l in blocks:
            b = layers[l]
            for m in (b.self_attn.q_proj, b.self_attn.k_proj, b.self_attn.v_proj, b.self_attn.o_proj,
                      b.mlp.gate_proj, b.mlp.up_proj, b.mlp.down_proj):
                A = nn.Parameter(torch.randn(rank, m.in_features, device=DEV) / math.sqrt(m.in_features))
                B = nn.Parameter(torch.zeros(m.out_features, rank, device=DEV))
                self.params += [A, B]
                self.handles.append(m.register_forward_hook(self._hook(A, B)))

    def _hook(self, A, B):
        def f(mod, inp, out):
            if not self.on: return out
            return out + (2.0 * (inp[0].float() @ A.T) @ B.T).to(out.dtype)           # alpha / rank = 2
        return f


class NewDim:
    """s [B, T, 30]: written by new rows on o_proj / down_proj inputs of blocks < R; reset at the embedding."""
    def __init__(self, blocks):
        self.s = None; self.on = True; self.params = []; self.handles = []
        self.handles.append(model.get_input_embeddings().register_forward_hook(self._reset))
        for l in blocks:
            for m in (layers[l].self_attn.o_proj, layers[l].mlp.down_proj):
                W = nn.Parameter(torch.zeros(30, m.in_features, device=DEV)); self.params.append(W)
                self.handles.append(m.register_forward_pre_hook(self._hook(W)))

    def _reset(self, mod, inp, out): self.s = None

    def _hook(self, W):
        def f(mod, inp):                                    # returns None: the host's own computation is untouched
            if not self.on: return
            x = inp[0].float() @ W.T
            self.s = x if self.s is None else self.s + x
        return f


blocks = list(range(R))
lora = LoRA(args.rank, blocks) if USE_LORA else None
nd = NewDim(blocks) if NEWDIM else None


# ------------------------------------------------------------------ quiet / random code directions (no fitting)
@torch.no_grad()
def subspaces():
    G = torch.zeros(D, D, device=DEV, dtype=torch.float64)
    def add(W, g):
        M = W.double() * g.double()[None, :]; G.add_(M.T @ M / (M ** 2).sum())
    for l in range(R, len(layers)):
        a, m = layers[l].self_attn, layers[l].mlp
        for W in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight): add(W, layers[l].input_layernorm.weight)
        for W in (m.gate_proj.weight, m.up_proj.weight): add(W, layers[l].post_attention_layernorm.weight)
    add(model.lm_head.weight, model.model.norm.weight)
    txt = [t for t in open(os.path.join(ROOT, "latent_write", "silent_text.txt")).read().split("\n\n") if len(t) > 40]
    Hs = []
    for ps in (S["P_task"][:150], txt):
        for i in range(0, len(ps), 25):
            e = enc(ps[i:i + 25]); h = model.model(**e, output_hidden_states=True).hidden_states[R]
            m = e.attention_mask.bool().clone(); m[torch.arange(len(m)), m.float().argmax(1)] = False
            Hs.append(h[m].double())
    H = torch.cat(Hs); mu = H.mean(0); C = (H - mu).T @ (H - mu) / len(H)
    _, Uc = torch.linalg.eigh(G / G.trace() + C / C.trace())
    Q, _ = torch.linalg.qr(torch.randn(D, 30, device=DEV, dtype=torch.float64, generator=torch.Generator(DEV).manual_seed(1)))
    return {"quiet": Uc[:, :30].float(), "random": Q.float()}


if not NEWDIM:
    E = subspaces()[ARM.split("_")[0]]
    logt = nn.Parameter(torch.tensor(0.0, device=DEV))          # one learned temperature
    MU = None


# ------------------------------------------------------------------ data
rng = random.Random(23)
def shot_prompt(items, q): return "".join(f"Q: {tasks.query(a, b, c, f)}\nA: {a*b+c}\n\n" for a, b, c, f in items) + f"Q: {q}\nA: "
def base_pool(n, seed): return [it for it in tasks.fit_items(S["test"], n * 2, seed=seed) if it[0] not in tasks.HOLD_ALL][:n]


FIT = base_pool(args.n_base, 17); SH = base_pool(4 * (args.n_base + args.n_ext), 29)
TRAIN = []
for k, (a, b, c, f) in enumerate(FIT):
    sh = SH[4 * k:4 * k + 4]; TRAIN.append((shot_prompt(sh, tasks.query(a, b, c, f)), [(x, y) for x, y, _, _ in sh] + [(a, b)]))
for k, (a, b, c, q, ctx) in enumerate(tasks.transfer_fit_items(args.n_ext)):
    sh = SH[4 * (args.n_base + k):4 * (args.n_base + k) + 4]
    TRAIN.append((shot_prompt(sh, q), [(x, y) for x, y, _, _ in sh] + [(a, b)]))
rng.shuffle(TRAIN); VAL = TRAIN[:300]; TRAIN = TRAIN[300:]
SPANS = {p: cp_positions(p) for p, _ in TRAIN + VAL}
assert all(len(SPANS[p]) == 5 for p, _ in TRAIN[:100])


@torch.no_grad()
def host_text(n, seed):
    """Host-sampled text (the frozen host's own distribution) for the KL term and the held-out harm check."""
    starts = ["The", "In", "A", "When", "My", "This", "Scientists", "After", "It", "There", "On", "We", "Many", "Yesterday"]
    out = []
    if lora: lora.on = False
    for i in range(0, n, 50):
        e = enc([starts[(i + j) % len(starts)] for j in range(50)])
        torch.manual_seed(seed + i)
        o = model.generate(**e, max_new_tokens=96, do_sample=True, top_p=0.95, temperature=1.0, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(o, skip_special_tokens=True)
    if lora: lora.on = True
    return out[:n]


TXT_TRAIN = host_text(400, 7); TXT_EVAL = host_text(100, 1007) + \
    [t for t in open(os.path.join(ROOT, "latent_write", "silent_text.txt")).read().split("\n\n") if len(t) > 40]
log("train", len(TRAIN), "val", len(VAL), "text", len(TXT_TRAIN), len(TXT_EVAL))


# ------------------------------------------------------------------ forward pieces
def read_logits(e, hs_R):
    """[B, T, 30] port logits from the trained channel."""
    if NEWDIM: return nd.s
    return logt.exp() * ((hs_R.float() - MU) @ E)


def kl_rows(lp, lq, mask):
    lp, lq = lp.float(), lq.float()
    k = (Fn.softmax(lp, -1) * (Fn.log_softmax(lp, -1) - Fn.log_softmax(lq, -1))).sum(-1)
    return k[mask].mean()


def step_batch(batch, train=True):
    ps = [p for p, _ in batch]; e = enc(ps); T = e.input_ids.shape[1]
    out = model(**e, output_hidden_states=not NEWDIM)
    z = read_logits(e, None if NEWDIM else out.hidden_states[R])
    rows, cols, ab = [], [], []
    for r, (p, abl) in enumerate(batch):
        padn = T - int(e.attention_mask[r].sum())
        for j, x in zip(SPANS[p], abl): rows.append(r); cols.append(padn + j - 1); ab.append(x)    # token before `)+`
    zz = z[torch.tensor(rows, device=DEV), torch.tensor(cols, device=DEV)]
    Y = digit_targets(ab).to(DEV)
    ce = sum(Fn.cross_entropy(zz[:, 10 * g:10 * g + 10], Y[:, 10 * g:10 * g + 10].argmax(1)) for g in range(3)) / 3
    ok = torch.stack([zz[:, 10 * g:10 * g + 10].argmax(1) == Y[:, 10 * g:10 * g + 10].argmax(1) for g in range(3)]).all(0)
    kl = torch.zeros((), device=DEV)
    if lora and args.beta > 0:
        with torch.no_grad():
            lora.on = False; ref = model(**e).logits; lora.on = True
        kl = kl_rows(ref, out.logits, e.attention_mask.bool())
    return ce, kl, ok.float().mean()


def text_kl(ps):
    e = enc(ps)
    with torch.no_grad():
        lora.on = False; ref = model(**e).logits; lora.on = True
    return kl_rows(ref, model(**e).logits, e.attention_mask.bool())


# natural mean at the operand token entering block R (frozen host), for the fixed quiet / random readout
if not NEWDIM:
    with torch.no_grad():
        if lora: lora.on = False
        acc_h = []
        for i in range(0, 300, 25):
            b = TRAIN[i:i + 25]; e = enc([p for p, _ in b]); T = e.input_ids.shape[1]
            hs = model.model(**e, output_hidden_states=True).hidden_states[R]
            for r, (p, _) in enumerate(b):
                padn = T - int(e.attention_mask[r].sum())
                acc_h += [hs[r, padn + j - 1].float() for j in SPANS[p]]
        Hn = torch.stack(acc_h); MU = Hn.mean(0)
        nat_sd = ((Hn - MU) @ E).std().item()               # natural spread of the readout at the operand token
        logt.data.fill_(-math.log(nat_sd)); res["readout_natural_sd"] = nat_sd   # start: natural activity has unit spread
        if lora: lora.on = True

params = (lora.params if lora else []) + (nd.params if nd else []) + ([] if NEWDIM else [logt])
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
nsteps = args.epochs * (len(TRAIN) // args.bs)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / nsteps))
res["n_params"] = sum(p.numel() for p in params)
log("arm", ARM, "trainable params", res["n_params"], "steps", nsteps)


@torch.no_grad()
def val():
    oks = []
    for i in range(0, len(VAL), 25):
        _, _, ok = step_batch(VAL[i:i + 25], train=False); oks.append(ok.item())
    return sum(oks) / len(oks)


res["curve"] = []; step = 0
if args.load:                                                 # evaluation only: reuse the saved trained parameters
    saved = torch.load(PT)
    for p_, q_ in zip(params, saved["params"]): p_.data.copy_(q_.to(DEV))
    if os.path.exists(f"{STEM}_dev.json"):
        old = json.load(open(f"{STEM}_dev.json")); res.update({k: v for k, v in old.items() if k.startswith("val_acc") or k == "curve"})
for ep in range(0 if args.load else args.epochs):
    random.Random(ep).shuffle(TRAIN)
    for i in range(0, len(TRAIN) - args.bs + 1, args.bs):
        ce, kl, ok = step_batch(TRAIN[i:i + args.bs])
        loss = ce + args.beta * kl
        if lora and args.beta > 0:
            j = (step * 4) % len(TXT_TRAIN); loss = loss + args.beta * text_kl(TXT_TRAIN[j:j + 4])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            res["curve"].append({"step": step, "ce": ce.item(), "kl": kl.item(), "acc": ok.item()})
            log(f"step {step}/{nsteps} ce {ce.item():.4f} kl {kl.item():.5f} batch acc {ok.item():.3f}")
    res[f"val_acc_ep{ep}"] = val(); log("epoch", ep, "val span acc", res[f"val_acc_ep{ep}"]); save()
for p in params: p.requires_grad_(False)
if not args.load: torch.save({"params": [p.detach().cpu() for p in params], "args": vars(args)}, PT)

# ------------------------------------------------------------------ evaluation: read accuracy on test sets
SEEN = [(a, b, c) for a, b, c, _ in FIT + SH]
TS = {**tasks.literal_sets(S["test"], args.n, split=args.split, avoid=SEEN), **tasks.transfer_sets(args.n, split=args.split)}
res["split"] = args.split
P = {k: [PRE + f"Q: {q}\nA: " for a, b, c, q, ctx in v] for k, v in TS.items()}
ANS = {k: [a * b + c for a, b, c, q, ctx in v] for k, v in TS.items()}


@torch.no_grad()
def read_acc(k):
    oks = []
    for i in range(0, len(P[k]), 25):
        ps = P[k][i:i + 25]; e = enc(ps)
        out = model.model(**e, output_hidden_states=not NEWDIM)
        z = read_logits(e, None if NEWDIM else out.hidden_states[R])
        cp = [cp_positions(p)[-1] for p in ps]; T = e.input_ids.shape[1]
        col = torch.tensor([T - len(toks(p)) + j - 1 for p, j in zip(ps, cp)], device=DEV)
        zz = z[torch.arange(len(ps), device=DEV), col]
        Y = digit_targets([(a, b) for a, b, *_ in TS[k][i:i + 25]]).to(DEV)
        oks.append(torch.stack([zz[:, 10 * g:10 * g + 10].argmax(1) == Y[:, 10 * g:10 * g + 10].argmax(1) for g in range(3)]).all(0))
    return torch.cat(oks).float().mean().item()


res["read"] = {k: read_acc(k) for k in TS}
log("read accuracy", {k: round(v * 100, 1) for k, v in res["read"].items()}); save()


# ------------------------------------------------------------------ harm
@torch.no_grad()
def harm():
    if lora is None:                                        # newdim only: the host is untouched; check bit-identity
        same = []
        for i in range(0, len(TXT_EVAL), 10):
            e = enc(TXT_EVAL[i:i + 10]); a = model(**e).logits
            nd.on = False; b = model(**e).logits; nd.on = True
            same.append(torch.equal(a, b))
        return {"text_kl": 0.0, "text_top1_kept": 1.0, "bit_identical_with_channel_off": all(same)}
    kls, same = [], []
    for i in range(0, len(TXT_EVAL), 10):
        e = enc(TXT_EVAL[i:i + 10]); m = e.attention_mask.bool()
        lora.on = False; a = model(**e).logits; lora.on = True; b = model(**e).logits
        kls.append(kl_rows(a, b, m).item()); same.append((a.argmax(-1) == b.argmax(-1))[m].float().mean().item())
    return {"text_kl": sum(kls) / len(kls), "text_top1_kept": sum(same) / len(same)}


@torch.no_grad()
def gen(prompts, imp=None, L=L):
    outs = []
    for i in range(0, len(prompts), 50):
        e = enc(prompts[i:i + 50])
        if imp is not None: imp.reset(); imp.attach(model, L)
        try:
            g = model.generate(**e, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            if imp is not None: imp.detach_()
        outs += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


def acc_of(k, outs): return sum(parse_int(o) == y for o, y in zip(outs, ANS[k])) / len(outs)


H = harm(); res["harm"] = H
P_or = [PRE + f"Q: {ctx}What is ({a*b})+{c}?\nA: " for a, b, c, q, ctx in TS["ref_a"]]
ANS["oracle"] = ANS["ref_a"]
res["harm"]["oracle_acc_trained"] = acc_of("oracle", gen(P_or))
if lora:
    lora.on = False; res["harm"]["oracle_acc_frozen"] = acc_of("oracle", gen(P_or)); lora.on = True
log("harm", res["harm"]); save()

# ------------------------------------------------------------------ end to end: T+L with the trained channel as the port input
if lora: lora.on = False                                      # writer banks are fitted on the frozen host, as step 2
if nd: nd.on = False
ENC, _ = fit_writers(S, LS); ENCF = fit_fill_bank(S, LS, args.nslot_fill, args.filler)
if lora: lora.on = True
if nd: nd.on = True
dummy = {"W": torch.zeros(D, 30), "b": torch.zeros(30)}
for L in LS:
    # the shipped 4-slot write / every inner token with the refitted fill bank / the same over digits and `*` only /
    # the shipped bank for the last 4 slots (" (" + P, fitted on plain "(P)+c" text) + the fill bank for slots 5..nslot
    ENCM = torch.cat([ENCF[L][:args.nslot_fill - NSLOT], ENC[L]], 0).reshape(-1, D).to(DEV)
    WRITES = {"keep": (NSLOT, {L: ENC[L].reshape(-1, D).to(DEV)}, "all"),
              "fill": (args.nslot_fill, {L: ENCF[L].reshape(-1, D).to(DEV)}, "all"),
              "fill_sym": (args.nslot_fill, {L: ENCF[L].reshape(-1, D).to(DEV)}, "sym"),
              "fillmix": (args.nslot_fill, {L: ENCM}, "all"), "fillmix_sym": (args.nslot_fill, {L: ENCM}, "sym")}
    for wname in args.writes.split(","):
        ns, Wb, fl = WRITES[wname]
        imp = PortImplant(model, tok, Wb, dummy, "TL", R, read_off=-1, kmax=args.kmax, nslot=ns, fill=fl)
        imp._port = lambda h, imp=imp: setattr(imp, "latf", snap(read_logits(None, h), 0.0))   # trained channel -> fixed port
        res[f"e2e_{wname}_L{L}"] = {k: acc_of(k, gen(P[k], imp, L)) for k in TS if k != "templates"}
        log(f"end to end T+L, L={L}, {wname} write", {k: round(v * 100, 1) for k, v in res[f"e2e_{wname}_L{L}"].items()}); save()
log("done")
