"""Is there a residual-stream subspace the host barely uses, where a hand-written digit code could live?

python loopcpu/dark.py [--rw 4] [--k 64]        -> loopcpu/out/dark_<model>.json

1. Read gain from the weights: G = sum over blocks of W^T W / ||W||_F^2 for every reader of the residual stream (Q, K, V
   with the input RMSNorm gain folded in; gate, up with the post-attention gain; the LM head with the final gain).
   Natural occupancy: C = covariance of the residual entering block rw over real prompts (task prompts and free text).
2. Candidate subspaces (k dims): "dark" = bottom eigenvectors of G/tr(G) + C/tr(C) (weakly read AND quiet);
   "dark_w" = bottom of G only; "random"; "top" = most-read directions of G.
3. A hand-written code: 30 orthonormal directions inside the subspace (a tens, a units, b; 10 each). Inject
   alpha * ||h|| * (e_at + e_au + e_b) / sqrt(3) at the operand position (the token before `)+`) entering block rw.
   Measure (a) KL of the next-token distribution at the answer position and on free text after the injected
   position, (b) top-1 agreement, (c) decode by the fixed projection + argmax at later blocks (does the code survive?).
No training here: this only says whether such a channel exists and how loud a write it tolerates.
"""
import os, sys, json, time, random, argparse
import torch, torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from lwv1 import load, setup, DEV

ap = argparse.ArgumentParser()
ap.add_argument("--rw", type=int, default=4); ap.add_argument("--k", type=int, default=64)
ap.add_argument("--alphas", default="0.05,0.1,0.25,0.5,1.0"); ap.add_argument("--reads", default="5,6,8,12,16,20")
args = ap.parse_args()
ALPHAS = [float(x) for x in args.alphas.split(",")]; READS = [int(x) for x in args.reads.split(",")]
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out")); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, f"dark_{TAG}.json")
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0); rng = random.Random(0)

tok, model = load()
S = setup("muladd", "mid")
D = model.config.hidden_size; layers = model.model.layers
res = {"model": TAG, "rw": args.rw, "k": args.k, "alphas": ALPHAS, "reads": READS}

# ------------------------------------------------------------------ 1. read gain from the weights
G = torch.zeros(D, D, device=DEV, dtype=torch.float64)
def add(W, gain):
    M = W.double() * gain.double()[None, :]
    G.add_(M.T @ M / (M ** 2).sum())
with torch.no_grad():
    for l, blk in enumerate(layers):
        if l < args.rw: continue                                  # only blocks that run after the write
        a, m = blk.self_attn, blk.mlp
        for W in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight): add(W, blk.input_layernorm.weight)
        for W in (m.gate_proj.weight, m.up_proj.weight): add(W, blk.post_attention_layernorm.weight)
    add(model.lm_head.weight, model.model.norm.weight)
ev, U = torch.linalg.eigh(G)
res["read_gain_spectrum"] = {q: ev[int(q * (D - 1))].item() / ev.median().item() for q in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.9, 1.0)}
log("read gain (eigenvalue / median) at quantiles", {k: round(v, 4) for k, v in res["read_gain_spectrum"].items()})

# ------------------------------------------------------------------ natural occupancy entering block rw
txt = [t for t in open(os.path.join(ROOT, "latent_write", "silent_text.txt")).read().split("\n\n") if len(t) > 40]
P_task = S["P_task"]
def enc(ps): return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)


@torch.no_grad()
def states(ps, layer, bs=25):
    out = []
    for i in range(0, len(ps), bs):
        e = enc(ps[i:i + bs]); hs = model.model(**e, output_hidden_states=True).hidden_states[layer]
        m = e.attention_mask.bool().clone(); first = m.float().argmax(1)
        m[torch.arange(len(first)), first] = False                 # drop each row's first token (attention-sink outliers)
        out.append(hs[m].double())
    return torch.cat(out)


H = torch.cat([states(P_task[:150], args.rw), states(txt, args.rw)])
mu = H.mean(0); C = ((H - mu).T @ (H - mu)) / len(H)
res["n_states_for_cov"] = len(H)
evc, Uc = torch.linalg.eigh(G / G.trace() + C / C.trace())
Q, _ = torch.linalg.qr(torch.randn(D, args.k, device=DEV, dtype=torch.float64))
SUB = {"dark": Uc[:, :args.k], "dark_w": U[:, :args.k], "random": Q, "top": U[:, -args.k:]}


def gain(Uk): return (torch.einsum("dk,de,ek->k", Uk, G, Uk).mean() / G.trace() * D).item()
def nvar(Uk): return (torch.einsum("dk,de,ek->k", Uk, C, Uk).mean() / C.trace() * D).item()
res["subspaces"] = {n: {"read_gain_vs_avg_dir": gain(Uk), "natural_var_vs_avg_dir": nvar(Uk),
                        "natural_mean_norm": (mu @ Uk).norm().item(), "typical_h_norm": H.norm(dim=1).median().item()}
                    for n, Uk in SUB.items()}
log("subspaces", json.dumps({n: {k: round(v, 4) for k, v in d.items()} for n, d in res["subspaces"].items()}))

# ------------------------------------------------------------------ 3. inject a hand-written code
CPFE = len(tok(P_task[0], add_special_tokens=False).input_ids) - max(
    j for j, t in enumerate(tok(P_task[0], add_special_tokens=False).input_ids) if tok.decode([t]) == ")+")
P_eval = P_task[150:300]; AB = [(a, b) for a, b, c in S["test"][150:300]]
TXT = txt[:40]


def code_dirs(Uk):
    """30 orthonormal directions inside the subspace: the first 30 basis vectors (hand-picked, not fitted)."""
    return Uk[:, :30].float()


def digits(a, b): return [a // 10, 10 + a % 10, 20 + b]


@torch.no_grad()
def forward(ps, pos_fn, codes, E, alpha, reads):
    e = enc(ps); T = e.input_ids.shape[1]
    if pos_fn is not None:
        pos = torch.tensor([pos_fn(r, T, e) for r in range(len(ps))], device=DEV)
        vec = torch.stack([E[:, c].sum(1) for c in codes]) / 3 ** 0.5    # [B, D], unit norm
    def pre(mod, a, kw):
        h = a[0] if a else kw["hidden_states"]; h = h.clone(); ix = torch.arange(len(pos), device=DEV)
        hn = h[ix, pos].float().norm(dim=-1, keepdim=True)
        h[ix, pos] += (alpha * hn * vec).to(h.dtype)
        if a: return (h,) + tuple(a[1:]), kw
        kw["hidden_states"] = h; return a, kw
    if pos_fn is None:                                                    # every position: one random code per token
        B, T = e.input_ids.shape
        vec = torch.stack([E[:, c].sum(1) for c in codes]).reshape(B, T, D) / 3 ** 0.5
        def pre(mod, a, kw):
            h = a[0] if a else kw["hidden_states"]
            h = h + (alpha * h.float().norm(dim=-1, keepdim=True) * vec * e.attention_mask[..., None]).to(h.dtype)
            if a: return (h,) + tuple(a[1:]), kw
            kw["hidden_states"] = h; return a, kw
        pos = torch.zeros(B, dtype=torch.long, device=DEV) - 1
    hd = layers[args.rw].register_forward_pre_hook(pre, with_kwargs=True) if alpha > 0 else None
    try:
        o = model(**e, output_hidden_states=bool(reads))
    finally:
        if hd: hd.remove()
    hs = {r: o.hidden_states[r][torch.arange(len(pos), device=DEV), pos].float() for r in reads}
    return o.logits, pos, e.attention_mask, hs


def kl(lp, lq):  # KL(p || q) from logits
    lp, lq = lp.float(), lq.float()
    return (Fn.softmax(lp, -1) * (Fn.log_softmax(lp, -1) - Fn.log_softmax(lq, -1))).sum(-1)


def measure(ps, pos_fn, codes, E, alpha, reads, last_only, bs=10):
    """Clean vs injected passes in chunks. last_only: KL / top-1 at the last position (the answer), else at every
    position after the injected one. Decode: fixed projection onto the code directions + argmax per digit group."""
    kls, same, dec = [], [], {r: [] for r in reads}
    for i in range(0, len(ps), bs):
        cd = codes[i:i + bs] if codes is not None else None
        if pos_fn is None:
            T = enc(ps[i:i + bs]).input_ids.shape[1]; cd = [c for _ in ps[i:i + bs] for c in rand_codes(T)]
        l0, pos, am, _ = forward(ps[i:i + bs], pos_fn, cd, E, 0.0, [])
        l1, pos, am, hs = forward(ps[i:i + bs], pos_fn, cd, E, alpha, reads)
        if last_only:
            kls.append(kl(l0[:, -1], l1[:, -1])); same.append((l0[:, -1].argmax(-1) == l1[:, -1].argmax(-1)).float())
        else:
            T = l0.shape[1]; after = (torch.arange(T, device=DEV)[None, :] > pos[:, None]) & am.bool()   # pos -1: all tokens
            kls.append(kl(l0, l1)[after]); same.append((l0.argmax(-1) == l1.argmax(-1))[after].float())
        for r in reads:
            z = (hs[r] - MU[r]) @ E; cc = torch.tensor(codes[i:i + bs], device=DEV)   # natural mean removed
            ok = [(z[:, 10 * g:10 * g + 10].argmax(1) == cc[:, g] - 10 * g) for g in range(3)]
            dec[r].append((ok[0] & ok[1] & ok[2]).float())
        del l0, l1
    out = {"kl": torch.cat(kls).mean().item(), "top1_same": torch.cat(same).mean().item()}
    if reads: out["decode_all_digits"] = {r: torch.cat(v).mean().item() for r, v in dec.items()}
    return out


def rand_codes(T): return [[rng.randint(1, 2), 10 + rng.randint(0, 9), 20 + rng.randint(4, 9)] for _ in range(T)]
MAXT = 0
qpos = lambda r, T, e: T - (CPFE + 1)
_acc = {r: [] for r in READS}
for i in range(0, 150, 25):                                               # natural mean at the operand position (fit prompts)
    _, _, _, hs0 = forward(P_task[i:i + 25], qpos, [[0, 10, 20]] * 25, torch.zeros(D, 30, device=DEV), 0.0, READS)
    for r in READS: _acc[r].append(hs0[r])
MU = {r: torch.cat(v).mean(0) for r, v in _acc.items()}                                    # the token before `)+` of the query
mpos = lambda r, T, e: T - int(e.attention_mask[r].sum()) + int(e.attention_mask[r].sum()) // 2   # middle of free text
task_codes = [digits(a, b) for a, b in AB]
txt_codes = [[rng.randint(1, 2), 10 + rng.randint(0, 9), 20 + rng.randint(4, 9)] for _ in TXT]
res["inject"] = {}
for name, Uk in SUB.items():
    E = code_dirs(Uk)
    for alpha in ALPHAS:
        st = {"task": measure(P_eval, qpos, task_codes, E, alpha, READS, True),
              "text": measure(TXT, mpos, txt_codes, E, alpha, [], False),
              "text_every_pos": measure(TXT, None, None, E, alpha, [], False)}
        res["inject"][f"{name}_a{alpha}"] = st
        log(name, "alpha", alpha, json.dumps(st))
    st0 = measure(P_eval, qpos, task_codes, E, 1e-9, READS, True)         # decode with no real write: chance level
    res["inject"][f"{name}_none"] = st0
    log(name, "no write: decode", st0["decode_all_digits"])
    json.dump(res, open(OUT, "w"), indent=1)
log("done")
