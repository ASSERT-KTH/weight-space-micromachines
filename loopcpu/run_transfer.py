"""Transfer test of the latent port: does a probe fitted on digits and number words read operands that are in no token?

python loopcpu/run_transfer.py [--nfit 4000] [--nfit_ref 3000] [--split dev]  -> $LC_OUT/transfer_<model>_<split>.json
    --split test: the held-out test sets (tasks.transfer_sets(split="test")); pass the --Rs / --grid chosen on dev.

Probes (ridge per digit, as step 2; fitted at every `)+` of prompts with random few-shot examples):
  base  digits and number words only; never sees a in tasks.HOLD_ALL, a world-knowledge phrase, a name or a computed value
  ref   base data + world-knowledge items (other facts), bound and computed items (other names and things):
        an upper reference for "is the value linearly readable at all here", not a zero-shot port
Test categories (300 items each): words (the step-2 implied bucket), heldout_num (a = 17 or 23), wk_a / wk_b (a fact
fills a / b), ref_a / ref_b (value bound to an earlier sentence, with a distractor), comp_a / comp_b (value computed
from an earlier sentence: had V+k, lost k), templates (new surface wording; probe read only).
Reports probe read accuracy at every R, and end-to-end accuracy of L and T+L with each probe on a small R x L grid,
next to plain, text oracle "(P)+c", and the token reader on the operands written as digits ("resolved").
"""
import os, sys, json, time, random, argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
import lwv1
from lwv1 import load, setup, fit_writers, parse_int, DEV
import tasks
from hreader import PortImplant, fit_probe, digit_targets, NSLOT

ap = argparse.ArgumentParser()
ap.add_argument("--nfit", type=int, default=4000); ap.add_argument("--nfit_ref", type=int, default=3000)
ap.add_argument("--Rs", default="2,4,6,8,10,12,14,16"); ap.add_argument("--grid", default="4:8,8:8,4:12,8:12,12:12")
ap.add_argument("--kmax", type=int, default=16); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--split", default="dev", choices=["dev", "test"])
args = ap.parse_args()
RS = [int(x) for x in args.Rs.split(",")]; GRID = [tuple(int(v) for v in g.split(":")) for g in args.grid.split(",")]
LS = sorted({L for _, L in GRID}); READ_OFF = -1
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out")); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, f"transfer_{TAG}_{args.split}.json")
BS = 50; t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0)

tok, model = load()
S = setup("muladd", "mid"); PRE = S["prefix"]
res = {"model": TAG, "read_off": READ_OFF, "kmax": args.kmax, "Rs": RS, "grid": GRID, "split": args.split}
save = lambda: json.dump(res, open(OUT, "w"), indent=1)


def toks(p): return [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
def cp_positions(p): return [j for j, x in enumerate(toks(p)) if x == ")+"]
def enc_batch(ps): return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)


# ------------------------------------------------------------------ test sets
def base_pool(n, seed):
    return [it for it in tasks.fit_items(S["test"], n * 2, seed=seed) if it[0] not in tasks.HOLD_ALL][:n]


FIT = base_pool(args.nfit, 17); SHOTS = base_pool(4 * (args.nfit + args.nfit_ref), 29)
TS = {**tasks.literal_sets(S["test"], args.n, split=args.split, avoid=[(a, b, c) for a, b, c, _ in FIT + SHOTS]),
      **tasks.transfer_sets(args.n, split=args.split)}
CATS = list(TS); E2E = [k for k in CATS if k != "templates"]
P = {k: [PRE + f"Q: {q}\nA: " for a, b, c, q, ctx in v] for k, v in TS.items()}
P_or = {k: [PRE + f"Q: {ctx}What is ({a*b})+{c}?\nA: " for a, b, c, q, ctx in v] for k, v in TS.items()}
P_res = {k: [PRE + f"Q: {ctx}What is ({a}*{b})+{c}?\nA: " for a, b, c, q, ctx in v] for k, v in TS.items()}
ANS = {k: [a * b + c for a, b, c, q, ctx in v] for k, v in TS.items()}
CPFE = {len(toks(p)) - cp_positions(p)[-1] for k in E2E for p in P[k]}
assert len(CPFE) == 1, CPFE; CPFE = CPFE.pop()
assert S["SLOT_FE"] == [CPFE + NSLOT - k for k in range(NSLOT)]
res["examples"] = {k: v[0][3] for k, v in TS.items()}
res["inner_len_max"] = {k: max(cp_positions(p)[-1] - max(j for j, x in enumerate(toks(p)[:cp_positions(p)[-1]]) if x in (" (", "(")) - 1
                               for p in P[k][:50]) for k in CATS}
log("examples", res["examples"]); log("max inner tokens", res["inner_len_max"])
assert max(res["inner_len_max"].values()) <= args.kmax - 1


# ------------------------------------------------------------------ does the host know the facts?
@torch.no_grad()
def knows(facts):
    out = {}
    for i, (ph, v) in enumerate(facts):
        shots = [f for f in facts if f[0] != ph][i % 5:i % 5 + 3]
        p = "".join(f"Q: What is the number of {s}?\nA: {w}\n\n" for s, w in shots) + f"Q: What is the number of {ph}?\nA:"
        g = model.generate(**enc_batch([p]), max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        out[ph] = [v, parse_int(tok.decode(g[0, -4:], skip_special_tokens=True))]
    return out


res["fact_check"] = ({**knows(tasks.FACTS_A), **knows(tasks.FACTS_B)} if args.split == "dev" else
                     {**knows(tasks.FACTS_A_TEST), **knows(tasks.FACTS_B_TEST)})
KNOWN = {ph for ph, (v, g) in res["fact_check"].items() if v == g}
log("host knows", len(KNOWN), "of", len(res["fact_check"]), "facts; wrong:",
    {ph: vg for ph, vg in res["fact_check"].items() if ph not in KNOWN}); save()


def known_item(k, it):
    if not k.startswith("wk"): return True
    q = it[3]; ph = q[q.index("the number of ") + 14:].split("*")[0].split(")")[0]
    return ph in KNOWN


KMASK = {k: [known_item(k, it) for it in v] for k, v in TS.items()}

# ------------------------------------------------------------------ probes
rf = random.Random(23)


def shot_prompt(items, query_text):
    return "".join(f"Q: {tasks.query(a, b, c, f)}\nA: {a*b+c}\n\n" for a, b, c, f in items) + f"Q: {query_text}\nA: "


P_base, AB_base = [], []
for k, (a, b, c, f) in enumerate(FIT):
    sh = SHOTS[4 * k:4 * k + 4]
    P_base.append(shot_prompt(sh, tasks.query(a, b, c, f))); AB_base.append([(x, y) for x, y, _, _ in sh] + [(a, b)])
P_ext, AB_ext = [], []
for k, (a, b, c, q, ctx) in enumerate(tasks.transfer_fit_items(args.nfit_ref)):
    sh = SHOTS[4 * (args.nfit + k):4 * (args.nfit + k) + 4]
    P_ext.append(shot_prompt(sh, q)); AB_ext.append([(x, y) for x, y, _, _ in sh] + [(a, b)])
assert all(len(cp_positions(p)) == 5 for p in P_base[:50] + P_ext[:50])


@torch.no_grad()
def collect_at(prompts, layers, offs=(0, -1), only_last=False, bs=16):
    out = {(l, o): [] for l in layers for o in offs}
    for i in range(0, len(prompts), bs):
        ps = prompts[i:i + bs]; enc = enc_batch(ps); T = enc.input_ids.shape[1]
        hs = model.model(**enc, output_hidden_states=True).hidden_states
        rows, cols = [], []
        for r, p in enumerate(ps):
            padn = T - int(enc.attention_mask[r].sum())
            for j in (cp_positions(p)[-1:] if only_last else cp_positions(p)): rows.append(r); cols.append(padn + j)
        rows = torch.tensor(rows, device=DEV); cols = torch.tensor(cols, device=DEV)
        for l in layers:
            for o in offs: out[l, o].append(hs[l][rows, cols + o].float().cpu())
        del hs
    torch.cuda.empty_cache()
    return {k: torch.cat(v) for k, v in out.items()}


H_b = collect_at(P_base, RS); H_e = collect_at(P_ext, RS)
Y_b = digit_targets([ab for row in AB_base for ab in row]); Y_e = digit_targets([ab for row in AB_ext for ab in row])
H_t = {k: collect_at(P[k], RS, only_last=True) for k in CATS}
Y_t = {k: digit_targets([(a, b) for a, b, c, q, ctx in v]) for k, v in TS.items()}
log("collected", {k: tuple(v.shape) for k, v in list(H_b.items())[:1]}, "+ ext", tuple(H_e[RS[0], 0].shape))


def acc(z, Y, mask=None):
    ok = [(z[:, 10 * g:10 * g + 10].argmax(1) == Y[:, 10 * g:10 * g + 10].argmax(1)) for g in range(3)]
    allok = ok[0] & ok[1] & ok[2]
    if mask is not None: allok = allok[torch.tensor(mask)]
    return allok.float().mean().item()


PROBES = {}; res["probe"] = {}
for R in RS:
    for ro in (0, -1):
        pb = fit_probe(H_b[R, ro], Y_b, dev=DEV)
        pe = fit_probe(torch.cat([H_b[R, ro], H_e[R, ro]]), torch.cat([Y_b, Y_e]), dev=DEV)
        PROBES["base", R, ro], PROBES["ref", R, ro] = pb, pe
        st = {"lam_base": pb["lam"], "lam_ref": pe["lam"], "val_base": pb["val_acc"], "val_ref": pe["val_acc"]}
        for k in CATS:
            for name, pr in (("base", pb), ("ref", pe)):
                z = H_t[k][R, ro] @ pr["W"] + pr["b"]
                st[f"{name}_{k}"] = acc(z, Y_t[k])
                if k.startswith("wk"): st[f"{name}_{k}_known"] = acc(z, Y_t[k], KMASK[k])
        res["probe"][f"R{R}_off{ro}"] = st
        log(f"probe R{R} off{ro}", {k: round(st[f"base_{k}"] * 100, 1) for k in CATS}, "| ref",
            {k: round(st[f"ref_{k}"] * 100, 1) for k in CATS})
save()
del H_b, H_e


# ------------------------------------------------------------------ diagnostic: is the value resolved anywhere? (last prompt token)
@torch.no_grad()
def collect_last(prompts, layers, bs=16):
    out = {l: [] for l in layers}
    for i in range(0, len(prompts), bs):
        hs = model.model(**enc_batch(prompts[i:i + bs]), output_hidden_states=True).hidden_states
        for l in layers: out[l].append(hs[l][:, -1].float().cpu())
        del hs
    return {l: torch.cat(v) for l, v in out.items()}


LR = sorted(set(RS) | {20, 24, model.config.num_hidden_layers - 2})
Hl_b, Hl_e = collect_last(P_base, LR), collect_last(P_ext, LR)
Yq_b = digit_targets([row[-1] for row in AB_base]); Yq_e = digit_targets([row[-1] for row in AB_ext])
Hl_t = {k: collect_last(P[k], LR) for k in CATS}
res["probe_last_token"] = {}
for R in LR:
    pb = fit_probe(Hl_b[R], Yq_b, dev=DEV); pe = fit_probe(torch.cat([Hl_b[R], Hl_e[R]]), torch.cat([Yq_b, Yq_e]), dev=DEV)
    st = {f"{n}_{k}": acc(Hl_t[k][R] @ pr["W"] + pr["b"], Y_t[k]) for k in CATS for n, pr in (("base", pb), ("ref", pe))}
    res["probe_last_token"][f"R{R}"] = st
    log(f"last-token probe R{R} base", {k: round(st[f"base_{k}"] * 100, 1) for k in CATS}, "| ref",
        {k: round(st[f"ref_{k}"] * 100, 1) for k in CATS})
save(); del Hl_b, Hl_e, Hl_t

# ------------------------------------------------------------------ end to end
ENC, fbar = fit_writers(S, LS)
D = model.config.hidden_size
Wbank = {l: ENC[l].reshape(-1, D).to(DEV) for l in LS}
p0 = PROBES["base", GRID[0][0], READ_OFF]
IMPS = {pol: PortImplant(model, tok, Wbank, p0, pol, GRID[0][0], read_off=READ_OFF, kmax=args.kmax) for pol in ("T", "L", "TL")}


@torch.no_grad()
def gen(prompts, imp=None, L=None):
    outs, fire = [], []
    for i0 in range(0, len(prompts), BS):
        enc = enc_batch(prompts[i0:i0 + BS]); first = {}
        if imp is not None:
            imp.reset(); imp.attach(model, L); orig = imp._write
            def hook(mod, a, kw, orig=orig):
                r = orig(mod, a, kw)
                if "G" not in first: first["G"] = imp.last[1].clone()
                return r
            imp.handles[-1].remove(); imp.handles[-1] = model.model.layers[L].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            g = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            if imp is not None: imp.detach_()
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        if imp is not None:
            T = enc.input_ids.shape[1]; fire += (first["G"][:, T - (CPFE + 1), 0] > 0.5).tolist()
    return outs, fire


def score(k, outs, fire=None):
    p = [parse_int(o) for o in outs]; ok = [x == y for x, y in zip(p, ANS[k])]
    d = {"acc": sum(ok) / len(ok)}
    if k.startswith("wk"): d["acc_known"] = sum(o for o, m in zip(ok, KMASK[k]) if m) / max(1, sum(KMASK[k]))
    if fire: d["fire"] = sum(fire) / len(fire)
    return d


for k in E2E:
    res[f"{k}_plain"] = score(k, gen(P[k])[0]); res[f"{k}_oracle"] = score(k, gen(P_or[k])[0])
    imp = IMPS["T"]; imp.R = GRID[0][0]
    o, f = gen(P_res[k], imp, GRID[0][1]); res[f"{k}_resolved_T"] = score(k, o, f)
    for R, L in GRID:
        for pn in ("base", "ref"):
            for pol in ("L", "TL"):
                imp = IMPS[pol]; imp.R = R; imp.tau = 0.0; imp.set_probe(PROBES[pn, R, READ_OFF])
                o, f = gen(P[k], imp, L); res[f"{k}_R{R}_L{L}_{pn}_{pol}"] = score(k, o, f)
    log(k, "plain", round(res[f"{k}_plain"]["acc"] * 100, 1), "oracle", round(res[f"{k}_oracle"]["acc"] * 100, 1),
        "resolved T", round(res[f"{k}_resolved_T"]["acc"] * 100, 1),
        {f"R{R}L{L}": (round(res[f"{k}_R{R}_L{L}_base_TL"]["acc"] * 100, 1), round(res[f"{k}_R{R}_L{L}_ref_TL"]["acc"] * 100, 1)) for R, L in GRID})
    save()
log("done")
