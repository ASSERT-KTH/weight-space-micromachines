"""Step 2: latent-port ablation on the latent_write (a*b)+c mid implant (Qwen3-0.6B-Base by default).

python loopcpu/run_port.py [--Ls 4,8,12] [--Rs 0,2,4,6,8,10,12] [--main_L 8] [--nfit 4000]
Env as latent_write (LW_MODEL, LW_DEV, LW_CAP_GB); output loopcpu/out/port_<model>.json (+ probes, writers).

Arms (per bucket literal / implied / mixed, n = 300 each, the same (a, b, c) triples):
  plain, text oracle `(P)+c`; T (token reader only = the shipped implant); L (latent port only); TL (token if literal,
  else port); TLagree (literal operands must agree with the port); Lshuf (port with digit classes permuted: does the
  output follow the scrambled value?); Lmean (where L fires, write the mean value code: no-information control).
Checks: compiled circuit vs Python mux reference (every slot, every policy, every bucket), non-slot positions
bit-identical entering block L, silent check on near-miss prompts (fired positions, bit-identical logits).
"""
import os, sys, json, time, random, re, argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
import lwv1
from lwv1 import load, setup, fit_writers, digit_feats, parse_int, collect, DEV
import tasks
from hreader import (PortImplant, fit_probe, digit_targets, SHUF, SHUF_INV, shuf_value, ref_spans, POLICIES, NSLOT, BLK, NP)

ap = argparse.ArgumentParser()
ap.add_argument("--Ls", default="4,8,12"); ap.add_argument("--Rs", default="0,2,4,6,8,10,12")
ap.add_argument("--main_L", type=int, default=8); ap.add_argument("--nfit", type=int, default=4000)
ap.add_argument("--taus", default="0,0.1,0.2,0.3,0.4,0.5")
args = ap.parse_args()
LS = [int(x) for x in args.Ls.split(",")]; RS = [int(x) for x in args.Rs.split(",")]
TAUS = [float(x) for x in args.taus.split(",")]
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out")); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, f"port_{TAG}.json")
BS = 50
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0)

tok, model = load()
S = setup("muladd", "mid")
TEST = S["test"]; N = len(TEST); assert S["cls"] == (2, 1, "+") and S["NS"] == NSLOT
FORMS = tasks.bucket_forms(TEST)
BUCKETS = list(FORMS)
PB = {bk: [S["prefix"] + f"Q: {tasks.query(a, b, c, f)}\nA: " for (a, b, c), f in zip(TEST, FORMS[bk])] for bk in BUCKETS}
assert PB["literal"] == S["P_task"]
ANS = [a * b + c for a, b, c in TEST]
ANS_SHUF = [shuf_value(a, b) + c for a, b, c in TEST]


def toks(p): return [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]


def cp_from_end(p):
    t = toks(p); j = max(k for k, x in enumerate(t) if x == ")+"); return len(t) - j, t[:j]


CP_FE = {cp_from_end(p)[0] for bk in BUCKETS for p in PB[bk]}
assert len(CP_FE) == 1, CP_FE; CP_FE = CP_FE.pop()
assert S["SLOT_FE"] == [CP_FE + NSLOT - k for k in range(NSLOT)], (S["SLOT_FE"], CP_FE)


def inner_len(p):
    _, t = cp_from_end(p); j = max(k for k, x in enumerate(t) if x in (" (", "(")); return len(t) - j - 1


INNER = {bk: [inner_len(p) for p in PB[bk]] for bk in BUCKETS}
res = {"model": TAG, "n": N, "cp_from_end": CP_FE, "slot_from_end": S["SLOT_FE"], "Ls": LS, "Rs": RS,
       "inner_len_hist": {bk: {str(k): INNER[bk].count(k) for k in sorted(set(INNER[bk]))} for bk in BUCKETS},
       "mixed_forms": {f: FORMS["mixed"].count(f) for f in ("mixA", "mixB")},
       "examples": {bk: [tasks.query(*TEST[i], FORMS[bk][i]) for i in range(3)] for bk in BUCKETS}}
log("buckets", res["inner_len_hist"], res["examples"])


def save(): json.dump(res, open(OUT, "w"), indent=1)


# ------------------------------------------------------------------ writers (as latent_write) and probes
ENC, fbar = fit_writers(S, LS)
D = model.config.hidden_size
Wbank = {l: ENC[l].reshape(-1, D).to(DEV) for l in LS}
Wmean = {l: torch.cat([torch.cat([(ENC[l][i][0] + fbar @ ENC[l][i][1:])[None], torch.zeros(BLK - 1, D)])
                       for i in range(NSLOT)]).to(DEV) for l in LS}
log("writers fitted", LS)

# probes. "all": fitted at every `)+` of prompts whose 4 shots are random items in random forms (so the port can read
# any span, shots included); "query": fitted at the query `)+` only, under the fixed eval prefix (reference arm Lq).
FIT = tasks.fit_items(TEST, args.nfit)
rf = random.Random(23)
SHOTPOOL = tasks.fit_items(TEST, 4 * args.nfit, seed=29)
P_fit_all, AB_all = [], []
for k, (a, b, c, f) in enumerate(FIT):
    shots = [SHOTPOOL[4 * k + j] for j in range(4)]
    P_fit_all.append("".join(f"Q: {tasks.query(sa, sb, sc, sf)}\nA: {sa*sb+sc}\n\n" for sa, sb, sc, sf in shots)
                     + f"Q: {tasks.query(a, b, c, f)}\nA: ")
    AB_all.append([(sa, sb) for sa, sb, sc, sf in shots] + [(a, b)])
P_fit_q = [S["prefix"] + f"Q: {tasks.query(a, b, c, f)}\nA: " for a, b, c, f in FIT]
assert all(cp_from_end(p)[0] == CP_FE for p in P_fit_q[:200])
SHOT_AB = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"\((\d+)\*(\d+)\)", S["prefix"])]
assert len(SHOT_AB) == 4


def cp_positions(p):
    t = toks(p); return [j for j, x in enumerate(t) if x == ")+"]


@torch.no_grad()
def collect_at(prompts, layers, offs=(0, -1), bs=16):
    """h entering each block in `layers` at every `)+` (+ offset) of each prompt -> {(layer, off): [n_spans_total, D]}."""
    out = {(l, o): [] for l in layers for o in offs}
    for i in range(0, len(prompts), bs):
        ps = prompts[i:i + bs]; enc = enc_batch(ps); T = enc.input_ids.shape[1]
        hs = model.model(**enc, output_hidden_states=True).hidden_states
        rows, cols = [], []
        for r, p in enumerate(ps):
            n = int(enc.attention_mask[r].sum()); padn = T - n
            for j in cp_positions(p): rows.append(r); cols.append(padn + j)
        rows = torch.tensor(rows, device=DEV); cols = torch.tensor(cols, device=DEV)
        for l in layers:
            for o in offs: out[l, o].append(hs[l][rows, cols + o].float().cpu())
        del hs
    torch.cuda.empty_cache()
    return {k: torch.cat(v) for k, v in out.items()}


def enc_batch(ps): return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)


Y_all = digit_targets([ab for row in AB_all for ab in row])
Y_q = digit_targets([(a, b) for a, b, c, f in FIT])
H_all = collect_at(P_fit_all, RS)
H_q = collect_at(P_fit_q, RS)                                  # 5 spans per prompt (4 fixed shots + query)
H_test = {bk: collect_at(PB[bk], RS) for bk in BUCKETS}
Y_test_spans = digit_targets([ab for a, b, c in TEST for ab in SHOT_AB + [(a, b)]])
isq = torch.tensor([j == 4 for _ in TEST for j in range(5)])
PROBES, PROBES_Q, res["probe"] = {}, {}, {}


def probe_acc(z, Y):
    okg = [(z[:, 10 * g:10 * g + 10].argmax(1) == Y[:, 10 * g:10 * g + 10].argmax(1)) for g in range(3)]
    return [o.float().mean().item() for o in okg], (okg[0] & okg[1] & okg[2]).float().mean().item()


for R in RS:
    for ro in (0, -1):
        pr = fit_probe(H_all[R, ro], Y_all, dev=DEV); PROBES[R, ro] = pr
        pq = fit_probe(H_q[R, ro][4::5], Y_q, dev=DEV); PROBES_Q[R, ro] = pq
        st = {"lam": pr["lam"], "val_acc_digits": pr["val_acc"], "lam_query_probe": pq["lam"], "val_acc_digits_query_probe": pq["val_acc"]}
        for bk in BUCKETS:
            for name, P_ in (("", pr), ("qprobe_", pq)):
                z = H_test[bk][R, ro].float() @ P_["W"] + P_["b"]
                st[f"{name}test_{bk}_query_digits"], st[f"{name}test_{bk}_query_all"] = probe_acc(z[isq], Y_test_spans[isq])
                st[f"{name}test_{bk}_shots_digits"], st[f"{name}test_{bk}_shots_all"] = probe_acc(z[~isq], Y_test_spans[~isq])
        res["probe"][f"R{R}_off{ro}"] = st
        log("probe R", R, "off", ro, {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v)
                                      for k, v in st.items() if "all" in k or k.startswith("val")})
del H_all, H_q, H_test
torch.save({"probes": {f"{k[0]}_{k[1]}": {"W": v["W"], "b": v["b"], "lam": v["lam"]} for k, v in PROBES.items()},
            "probes_query": {f"{k[0]}_{k[1]}": {"W": v["W"], "b": v["b"], "lam": v["lam"]} for k, v in PROBES_Q.items()},
            "ENC": ENC, "fbar": fbar}, os.path.join(OUTD, f"port_fitted_{TAG}.pt"))
save()
VAL = lambda R, ro: sum(res["probe"][f"R{R}_off{ro}"]["val_acc_digits"])          # held-out split of the fit items, not test
READ_OFF = max((0, -1), key=lambda ro: sum(VAL(R, ro) for R in RS if R <= args.main_L))
res["read_off"] = READ_OFF
log("read offset used for the arms:", READ_OFF)

# ------------------------------------------------------------------ implants (one per policy; R / probe / tau / bank switched in place)
IMPS = {pol: PortImplant(model, tok, Wbank, PROBES[RS[0], READ_OFF], pol, RS[0], read_off=READ_OFF) for pol in POLICIES}
res["circuit_units"] = {pol: [IMPS[pol].net.n_units, IMPS[pol].net.nnz] for pol in POLICIES}
log("circuits", res["circuit_units"])


def configure(pol, R, L, tau=0.0, perm=None, bank=None, probes=None):
    imp = IMPS[pol]; imp.R, imp.tau = R, tau; imp.set_probe((probes or PROBES)[R, READ_OFF], perm)
    imp.Wbank = bank if bank is not None else Wbank
    return imp


@torch.no_grad()
def gen(prompts, imp=None, L=None):
    outs, fire, pval = [], [], []
    for i0 in range(0, len(prompts), BS):
        enc = enc_batch(prompts[i0:i0 + BS]); first = {}
        if imp is not None:
            imp.reset(); imp.attach(model, L)
            orig = imp._write
            def hook(mod, a, kw, orig=orig):
                r = orig(mod, a, kw)
                if "G" not in first: first["G"], first["dbg"] = imp.last[1].clone(), imp.last[2].clone()
                return r
            imp.handles[-1].remove(); imp.handles[-1] = model.model.layers[L].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            g = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            if imp is not None: imp.detach_()
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        if imp is not None:
            T = enc.input_ids.shape[1]; q = T - (CP_FE + 1)              # query slot 4 (the token before `)+`)
            fire += (first["G"][:, q, 0] > 0.5).tolist(); pval += first["dbg"][:, q, 0].round().long().tolist()
    return outs, fire, pval


def score(outs, fire=None, pval=None):
    p = [parse_int(o) for o in outs]
    d = {"acc": sum(x == y for x, y in zip(p, ANS)) / N, "follow": sum(x == y for x, y in zip(p, ANS_SHUF)) / N}
    if fire:
        d["fire"] = sum(fire) / N
        d["P_correct"] = sum(f and v == a * b for f, v, (a, b, c) in zip(fire, pval, TEST)) / N
        d["P_shuf"] = sum(f and v == shuf_value(a, b) for f, v, (a, b, c) in zip(fire, pval, TEST)) / N
        d["acc_when_fired"] = sum(f and x == y for f, x, y in zip(fire, p, ANS)) / max(1, sum(fire))
    return d


def by_inner(outs, bk):
    p = [parse_int(o) for o in outs]; d = {}
    for k in sorted(set(INNER[bk])):
        idx = [i for i in range(N) if INNER[bk][i] == k]
        d[str(k)] = [len(idx), sum(p[i] == ANS[i] for i in idx) / len(idx)]
    return d


# ------------------------------------------------------------------ baselines
for bk in BUCKETS:
    o, _, _ = gen(PB[bk]); res[f"plain_{bk}"] = score(o); res[f"plain_{bk}"]["by_inner"] = by_inner(o, bk)
o, _, _ = gen(S["P_or_true"]); res["text_oracle"] = score(o)
log("plain", {bk: res[f"plain_{bk}"]["acc"] for bk in BUCKETS}, "oracle", res["text_oracle"]["acc"]); save()

# ------------------------------------------------------------------ arms over the R x L grid
for L in LS:
    for bk in BUCKETS:
        o, f, v = gen(PB[bk], configure("T", min(RS), L), L); res[f"L{L}_T_{bk}"] = score(o, f, v)
    log(f"L{L} T", {bk: round(res[f'L{L}_T_{bk}']['acc'] * 100, 1) for bk in BUCKETS})
    for R in [r for r in RS if r <= L]:
        for arm, pol, kw in [("L", "L", {}), ("TL", "TL", {}), ("TLagree", "TLagree", {}),
                             ("Lshuf", "L", {"perm": SHUF_INV}), ("Lmean", "L", {"bank": Wmean})]:
            for bk in BUCKETS:
                o, f, v = gen(PB[bk], configure(pol, R, L, **kw), L)
                res[f"L{L}_R{R}_{arm}_{bk}"] = sc = score(o, f, v)
                if arm in ("L", "TL"): sc["by_inner"] = by_inner(o, bk)
        log(f"L{L} R{R}", {arm: {bk: round(res[f'L{L}_R{R}_{arm}_{bk}']['follow' if arm == 'Lshuf' else 'acc'] * 100, 1)
                                 for bk in BUCKETS} for arm in ("L", "TL", "TLagree", "Lshuf", "Lmean")})
        save()

# main configuration: the read layer (<= main write layer) whose probe is best on the held-out fit split
ML = args.main_L
MR = max([r for r in RS if r <= ML], key=lambda r: VAL(r, READ_OFF))
res["main"] = {"L": ML, "R": MR}
log("main config L", ML, "R", MR)

# abstention threshold sweep (fire rate vs accuracy)
for tau in TAUS:
    for arm in ("L", "TL"):
        for bk in BUCKETS:
            o, f, v = gen(PB[bk], configure(arm, MR, ML, tau=tau), ML); res[f"tau{tau}_{arm}_{bk}"] = score(o, f, v)
    log("tau", tau, {arm: {bk: (round(res[f'tau{tau}_{arm}_{bk}']['acc'] * 100, 1), round(res[f'tau{tau}_{arm}_{bk}']['fire'] * 100, 1))
                           for bk in BUCKETS} for arm in ("L", "TL")})
save()

# reference arm Lq: the port with the query-only probe (fitted at the query `)+` under the fixed prefix only)
for bk in BUCKETS:
    o, f, v = gen(PB[bk], configure("L", MR, ML, probes=PROBES_Q), ML); res[f"Lq_{bk}"] = score(o, f, v)
log("Lq (query-only probe)", {bk: round(res[f"Lq_{bk}"]["acc"] * 100, 1) for bk in BUCKETS}); save()


# ------------------------------------------------------------------ checks at the main configuration
@torch.no_grad()
def circuit_check(pol, prompts):
    imp = configure(pol, MR, ML); bad_g = bad_P = nslot = 0
    for i0 in range(0, len(prompts), BS):
        enc = enc_batch(prompts[i0:i0 + BS]); imp.reset(); imp.attach(model, ML)
        model.model(**enc); imp.detach_()
        F, G, dbg = imp.last; lat = imp.latf; T = enc.input_ids.shape[1]
        for r in range(G.shape[0]):
            ids = enc.input_ids[r][enc.attention_mask[r].bool()].tolist(); padn = T - len(ids)
            ref = ref_spans([tok.decode([i]) for i in ids], lat[r, padn:].cpu(), pol, READ_OFF)
            fired = {int(p) - padn for p in (G[r, :, 0] > 0.5).nonzero().flatten().tolist()}
            bad_g += len(fired ^ set(ref)); nslot += len(ref)
            for s_, (i, P, a, b) in ref.items():
                if s_ in fired:
                    row = F[r, padn + s_]; want = torch.zeros_like(row); blk = (i - 1) * BLK
                    want[blk] = 1; want[blk + 1:blk + BLK] = digit_feats([P], NP)[0].to(row.device)
                    bad_P += int(not torch.equal(row, want) or int(dbg[r, padn + s_, 0]) != P)
    return {"slots_fired_ref": nslot, "slot_mismatch": bad_g, "value_mismatch": bad_P}


res["circuit_check"] = {f"{pol}_{bk}": circuit_check(pol, PB[bk]) for pol in POLICIES for bk in BUCKETS}
log("circuit check", res["circuit_check"]); save()


@torch.no_grad()
def residual_check(pol, prompts):
    imp = configure(pol, MR, ML); ok = True; maxabs = 0.0
    for i0 in range(0, len(prompts), BS):
        enc = enc_batch(prompts[i0:i0 + BS]); imp.reset(); imp.capture = []; imp.attach(model, ML)
        model.model(**enc); imp.detach_()
        h_in, h_out = imp.capture[0]; imp.capture = None
        nonslot = imp.last[1][..., 0] < 0.5
        ok &= bool(torch.equal(h_in[nonslot], h_out[nonslot])); maxabs = max(maxabs, imp.maxabs)
    return {"nonslot_bit_equal": ok, "max_abs_h": maxabs}


res["residual_check"] = {f"{pol}_{bk}": residual_check(pol, PB[bk]) for pol in ("T", "L", "TL") for bk in BUCKETS}
log("residual check", res["residual_check"])


def silent_prompts():
    r = random.Random(7); pre = S["prefix"]
    shots_mul = re.sub(r"\((\d+)\*(\d+)\)", lambda m: f"({int(m.group(1))*int(m.group(2))})", pre)
    sets = {
        "a*b_no_parens": [shots_mul + f"Q: What is {r.randint(11,49)}*{r.randint(3,29)}?\nA: " for _ in range(50)],
        "(a+b)*c": [shots_mul + f"Q: What is ({r.randint(11,49)}+{r.randint(3,29)})*{r.randint(2,9)}?\nA: " for _ in range(50)],
        "(a*b)*c": [shots_mul + f"Q: What is ({r.randint(11,49)}*{r.randint(3,29)})*{r.randint(2,9)}?\nA: " for _ in range(50)],
        "(d*ddd)+c": [shots_mul + f"Q: What is ({r.randint(1,9)}*{r.randint(100,999)})+{r.randint(1,9)}?\nA: " for _ in range(50)],
        "free_text": [t for t in open(os.path.join(ROOT, "latent_write", "silent_text.txt")).read().split("\n\n") if len(t) > 40][:50],
        "(P)+c_oracle": [shots_mul + p[len(pre):] for p in S["P_or_true"][:100]],
    }
    return sets


@torch.no_grad()
def silent_check(pol, prompts, tau=0.0):
    imp = configure(pol, MR, ML, tau=tau); nb = eq = 0; fired = 0.0; n_fired_prompts = 0
    for i0 in range(0, len(prompts), 25):
        enc = enc_batch(prompts[i0:i0 + 25]); lp = model(**enc).logits
        imp.reset(); imp.attach(model, ML); li = model(**enc).logits; imp.detach_()
        G = imp.last[1][..., 0]; fired += G.sum().item(); n_fired_prompts += int((G.sum(1) > 0).sum())
        nb += 1; eq += int(torch.equal(lp, li))
    return {"batches": nb, "logits_bit_identical_batches": eq, "fired_positions": fired,
            "prompts_with_a_write": n_fired_prompts, "n_prompts": len(prompts)}


SP = silent_prompts()
res["silent"] = {"T": {k: silent_check("T", v) for k, v in SP.items()}}
for tau in TAUS:
    for pol in ("L", "TL"): res["silent"][f"{pol}_tau{tau}"] = {k: silent_check(pol, v, tau) for k, v in SP.items()}
log("silent", json.dumps(res["silent"]))
save(); log("done")
