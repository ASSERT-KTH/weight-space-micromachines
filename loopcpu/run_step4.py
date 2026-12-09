"""Step 4: the universal implant (latent port + looping CPU) vs every arm, on implied-operand and variable-step tasks.

python loopcpu/run_step4.py --stage probe --split dev|test         fit port probes (fit split; cached), probe accuracy
python loopcpu/run_step4.py --stage base  --split dev|test         plain / text oracle / text the write stands for /
                                                                   Python tool / fixed-function implant
python loopcpu/run_step4.py --stage grid  --split dev --mode single|two     R x L x policy grid (dev only)
python loopcpu/run_step4.py --stage final --split dev|test --sel results/step4_selection.json
                                                                   selected configs, controls, abstention and fixed-K curves
Outputs in $LC_OUT (default loopcpu/out/step4): step4_<stage>_<model>_<split>[_<mode>].json. Per run and set: accuracy,
per-item correctness (bit string, for paired bootstraps), fire / abstain / timeout rates, loaded-value accuracy,
CPU steps, seconds per item. See tasks4.py (items), port4.py (implant), select4.py (pre-registered selection rule).
"""
import os, sys, json, time, argparse, statistics
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from lwv1 import load, collect, parse_int, DEV
import progreader as pr
import tasks4 as T4
import port4 as P4
from vwriter import fit_vbank

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["probe", "base", "grid", "final"])
ap.add_argument("--split", default="dev", choices=["dev", "test"])
ap.add_argument("--mode", default="single", choices=["single", "two"])
ap.add_argument("--n", type=int, default=200); ap.add_argument("--nfit", type=int, default=4000)
ap.add_argument("--Rs", default="4,8,12,16,20,24"); ap.add_argument("--Ls", default="4,8,12")
ap.add_argument("--budget", type=int, default=1024); ap.add_argument("--sel", default=None)
ap.add_argument("--fixedL", type=int, default=8)
args = ap.parse_args()
RS = [int(x) for x in args.Rs.split(",")]; LS = [int(x) for x in args.Ls.split(",")]
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out", "step4")); os.makedirs(OUTD, exist_ok=True)
suffix = f"_{args.mode}" if args.stage == "grid" else ""
OUT = os.path.join(OUTD, f"step4_{args.stage}_{TAG}_{args.split}{suffix}.json")
if args.stage == "grid": assert args.split == "dev", "the grid is for selection: dev only"
if args.stage == "final" and args.split == "test": assert args.sel, "test runs only at the dev-selected configs"
BS = 50; t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0)

tok, model = load(); D = model.config.hidden_size
sp = P4.Spec4.from_tok(tok)
toks = lambda p: [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
N_SUF = len(toks(")+42?\nA: "))                                      # the query's `)+` is N_SUF tokens from the end
res = {"model": TAG, "args": vars(args), "n_tx": len(sp.tx), "mmax": P4.MMAX4}
if os.path.exists(OUT): res.update(json.load(open(OUT)))
save = lambda: json.dump(res, open(OUT, "w"), indent=1)

SETS, DROP = T4.sets(args.split, args.n, tok, P4.MMAX4)
NAMES = list(SETS)
res["dropped_unwritable"] = DROP
PR = {k: [pr.PREFIX + f"Q: {it['q']}\nA: " for it in v] for k, v in SETS.items()}
ANS = {k: [it["ans"] for it in v] for k, v in SETS.items()}
for k in NAMES:                                                       # suffix length is constant (c has 2 digits)
    for p in PR[k][:20]: assert toks(p)[-N_SUF] == ")+", (k, toks(p)[-12:])
res["examples"] = {k: SETS[k][0]["q"] for k in NAMES}


def enc_batch(ps): return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)


def bits(ok): return "".join("1" if o else "0" for o in ok)


def summarize(k, outs, extra=None):
    ok = [parse_int(o) == y for o, y in zip(outs, ANS[k])]
    d = {"acc": sum(ok) / len(ok), "ok": bits(ok)}
    if extra: d.update(extra)
    return d


@torch.no_grad()
def gen_plain(prompts, max_new=8):
    outs = []
    for i in range(0, len(prompts), BS):
        e = enc_batch(prompts[i:i + BS])
        g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


# ------------------------------------------------------------------ probes (fit split only; cached per model)
PROBE_PT = os.path.join(OUTD, f"probes_{TAG}.pt")
POS = {"single": N_SUF, "two": 1}                                     # read position, tokens from the end


def get_probes():
    if os.path.exists(PROBE_PT): return torch.load(PROBE_PT)
    items = T4.fit_items(args.nfit, tok, P4.MMAX4)
    H = collect([pr.PREFIX + f"Q: {it['q']}\nA: " for it in items], RS, [POS["single"], POS["two"]])
    Y = P4.digit_targets4(items)
    probes = {}
    for R in RS:
        for j, mode in enumerate(("single", "two")):
            probes[mode, R] = P4.fit_probe4(H[R][:, j], Y, dev=DEV)
            log("probe", mode, R, "val acc per digit", [round(a, 3) for a in probes[mode, R]["val_acc"]], "lam", probes[mode, R]["lam"])
    torch.save(probes, PROBE_PT)
    return probes


def need(it):
    """Probe digit groups that matter for the item's implied operand(s): x (0, 1), y (2, 3)."""
    if it["src"] == "lit": return [0, 1] + ([2, 3] if it["f"] in T4.TWO else [])
    if it["f"] in T4.TWO and it["src"] != "words": return [0, 1] if it["role"] == "x" else [2, 3]
    return [0, 1] + ([2, 3] if it["f"] in T4.TWO else [])


VB_PT = os.path.join(OUTD, f"vbank_{TAG}.pt")


def get_vbank():
    """Variable-width writer bank (vwriter.py) over spans of up to MMAX4 tokens; cached per model."""
    if os.path.exists(VB_PT): return torch.load(VB_PT)
    ENC = fit_vbank([4, 8, 12, 16], mmax=P4.MMAX4); torch.save(ENC, VB_PT)
    return ENC


if args.stage == "probe":
    get_vbank(); log("writer bank ready")
    probes = get_probes()
    res["fit_val_acc"] = {f"{m}_R{R}": p["val_acc"] for (m, R), p in probes.items()}
    allp = [p for k in NAMES for p in PR[k]]; allit = [it for k in NAMES for it in SETS[k]]
    H = collect(allp, RS, [POS["single"], POS["two"]])
    Y = P4.digit_targets4(allit)
    for (mode, R), p in probes.items():
        z = H[R][:, 0 if mode == "single" else 1].float() @ p["W"] + p["b"]
        dig = torch.stack([z[:, 10 * g:10 * g + 10].argmax(1) == Y[:, 10 * g:10 * g + 10].argmax(1) for g in range(P4.NG)], 1)
        i0 = 0
        for k in NAMES:
            n = len(SETS[k]); dk = dig[i0:i0 + n]
            val = [all(bool(dk[i, g]) for g in need(it)) for i, it in enumerate(SETS[k])]
            res.setdefault(f"probe_{mode}_R{R}", {})[k] = {"digit_acc": dk.float().mean(0).tolist(), "value_acc": sum(val) / n}
            i0 += n
        log("probe", mode, R, {k: round(res[f"probe_{mode}_R{R}"][k]["value_acc"] * 100) for k in NAMES})
    save(); log("done"); sys.exit()


# ------------------------------------------------------------------ base arms
if args.stage == "base":
    from lwv1 import setup, fit_writers
    for k in NAMES:
        if f"{k}_plain" in res: continue
        tt = time.time(); res[f"{k}_plain"] = summarize(k, gen_plain(PR[k])); res[f"{k}_plain"]["s_per_item"] = (time.time() - tt) / len(PR[k])
        res[f"{k}_oracle"] = summarize(k, gen_plain([pr.PREFIX + f"Q: {it['ctx']}What is ({it['P']})+{it['c']}?\nA: " for it in SETS[k]]))
        res[f"{k}_textproxy"] = summarize(k, gen_plain([pr.PREFIX + f"Q: {it['ctx']}What is ({pr.oracle_inner(it['P'], T4.span_len(tok, it))})+{it['c']}?\nA: "
                                                         for it in SETS[k]]))
        tt = time.time()
        code = [o.split("\n")[0] for o in gen_plain([T4.TOOL_PREFIX + f"Q: {it['q']}\nCode:" for it in SETS[k]], max_new=24)]
        ntok = [len(tok(c, add_special_tokens=False).input_ids) + 1 for c in code]
        ok = [T4.run_tool(c) == a for c, a in zip(code, ANS[k])]
        res[f"{k}_tool"] = {"acc": sum(ok) / len(ok), "ok": bits(ok), "gen_tokens_mean": statistics.mean(ntok),
                            "s_per_item": (time.time() - tt) / len(code), "invalid": sum(T4.run_tool(c) is None for c in code) / len(code),
                            "example": code[0]}
        log(k, {a: round(res[f"{k}_{a}"]["acc"] * 100, 1) for a in ("plain", "oracle", "textproxy", "tool")}, "| code:", code[0])
        save()
    # the repo's fixed-function implant (latent_write (a*b)+c, shipped 4-slot bank at L, its own shipped prefix): mul only
    from hreader import PortImplant
    S = setup("muladd", "mid"); ENC, _ = fit_writers(S, [args.fixedL])
    Wb = {args.fixedL: ENC[args.fixedL].reshape(-1, D).to(DEV)}
    dummy = {"W": torch.zeros(D, 30), "b": torch.zeros(30)}
    imp = PortImplant(model, tok, Wb, dummy, "T", args.fixedL)
    for k in [k for k in NAMES if k.startswith("mul_")]:
        outs = []
        ps = [S["prefix"] + f"Q: {it['q']}\nA: " for it in SETS[k]]
        for i in range(0, len(ps), BS):
            e = enc_batch(ps[i:i + BS]); imp.reset(); imp.attach(model, args.fixedL)
            try: g = model.generate(**e, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            finally: imp.detach_()
            outs += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
        res[f"{k}_fixed"] = summarize(k, outs)
        res[f"{k}_fixed_plainprefix"] = summarize(k, gen_plain(ps))
        log(k, "fixed-function implant", round(res[f"{k}_fixed"]["acc"] * 100, 1), "(its prefix, no implant:",
            round(res[f"{k}_fixed_plainprefix"]["acc"] * 100, 1), ")")
        save()
    log("done"); sys.exit()


# ------------------------------------------------------------------ implant runs
probes = get_probes()
ENC = get_vbank()
WB = {L: ENC[L].reshape(-1, D) for L in ENC}

ZCACHE = {}


@torch.no_grad()
def first_pass_logits(k):
    """Two mode: probe logits at the last prompt token for every R (one unmodified prefill per item, shared across
    runs here; counted as one extra prefill per item in the cost)."""
    if k in ZCACHE: return ZCACHE[k]
    out = {R: [] for R in RS}
    for i in range(0, len(PR[k]), BS):
        e = enc_batch(PR[k][i:i + BS])
        hs = model.model(**e, output_hidden_states=True).hidden_states
        for R in RS:
            p = probes["two", R]
            out[R].append((hs[R][:, -1].float() @ p["W"].to(DEV) + p["b"].to(DEV)).cpu())
        del hs
    ZCACHE[k] = {R: torch.cat(v) for R, v in out.items()}
    return ZCACHE[k]


def run(policy, mode, R, L, tau=0.0, ctrl=None, budget=None, sets=None):
    """One implant configuration on every set -> {set: summary}."""
    budget = budget or args.budget
    probe = probes[mode, R] if policy != "T" else None
    imp = P4.Implant4(model, tok, sp, {L: WB[L]}, probe, policy, R, mode=mode, tau=tau, budget=budget, ctrl=ctrl)
    out = {}
    for k in (sets or NAMES):
        outs, rows = [], []
        tt = time.time()
        z = first_pass_logits(k)[R] if (mode == "two" and policy != "T") else None
        for i in range(0, len(PR[k]), BS):
            e = enc_batch(PR[k][i:i + BS]); T = e.input_ids.shape[1]; qcp = T - N_SUF; nb = e.input_ids.shape[0]
            imp.reset()
            if z is not None:
                imp.ext = P4.control(P4.snap4(z[i:i + nb].to(DEV), tau), ctrl, probe)
            imp.attach(model, L)
            try: g = model.generate(**e, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            finally: imp.detach_()
            outs += tok.batch_decode(g[:, T:], skip_special_tokens=True)
            assert imp.maxabs < 1e5
            C = imp.calls; C = C[C[:, 1] == qcp]; A_ = imp.abstained; A_ = A_[A_[:, 1] == qcp]
            byrow = {int(c[0]): c.tolist() for c in C}; ab = set(A_[:, 0].tolist())
            for b in range(nb):
                it = SETS[k][i + b]
                if b in byrow:
                    _, _, f, x, y, Pv, st, tx_, ty_ = byrow[b]
                    yy = it["y"] if it["f"] in T4.TWO else 0
                    rows.append(dict(fire=1, x_ok=int(x == it["x"] and y == yy), P_ok=int(Pv == it["P"]), timeout=int(Pv < 0), steps=st,
                                     follow=int(Pv >= 0 and parse_int(outs[i + b]) == Pv + it["c"]), wrongP=int(Pv >= 0 and Pv != it["P"])))
                else:
                    rows.append(dict(fire=0, abstain=int(b in ab)))
        dt = time.time() - tt
        fired = [r for r in rows if r["fire"]]
        st = [r["steps"] for r in fired]
        out[k] = summarize(k, outs, {
            "fire": len(fired) / len(rows), "abstain": sum(r.get("abstain", 0) for r in rows) / len(rows),
            "loaded_ok": sum(r["x_ok"] for r in fired) / len(rows), "P_ok": sum(r["P_ok"] for r in fired) / len(rows),
            "timeout": sum(r["timeout"] for r in fired) / len(rows),
            "follow": sum(r["follow"] for r in fired) / max(1, len(fired)),                     # answer = loaded P + c
            "n_wrongP": sum(r["wrongP"] for r in fired),
            "follow_wrongP": sum(r["follow"] for r in fired if r["wrongP"]) / max(1, sum(r["wrongP"] for r in fired)),
            "steps": [min(st), statistics.median(st), max(st)] if st else None, **({"steps_all": st} if args.stage == "final" else {}),
            "s_per_item": dt / len(rows)})
    return out


def brief(r): return round(100 * statistics.mean(v["acc"] for v in r.values()), 1)


if args.stage == "grid":
    if args.mode == "single":
        for L in LS:
            key = f"T_L{L}"
            if key not in res: res[key] = run("T", "single", L, L); save()
            log(key, brief(res[key]), {k: round(v["acc"] * 100) for k, v in res[key].items()})
    for L in LS:
        for R in RS:
            if args.mode == "single" and R > L: continue
            for pol in ("L", "TL", "TLagree"):
                key = f"{pol}_{args.mode}_R{R}_L{L}"
                if key in res: continue
                res[key] = run(pol, args.mode, R, L); save()
                log(key, brief(res[key]), {k: round(v["acc"] * 100) for k, v in res[key].items()})
    log("done"); sys.exit()


if args.stage == "final":
    sel = json.load(open(args.sel))[TAG]
    res["selection"] = sel
    for pol, c in sel["policies"].items():
        key = f"{pol}_{c['mode']}_R{c['R']}_L{c['L']}"
        if key not in res: res[key] = run(pol, c["mode"], c["R"], c["L"]); save()
        log("selected", key, brief(res[key]))
    c = sel["policies"]["TL"]
    for ctrl in ("corrupt", "mean", "shuffle"):
        key = f"TL_ctrl_{ctrl}"
        if key not in res: res[key] = run("TL", c["mode"], c["R"], c["L"], ctrl=ctrl); save()
        log(key, brief(res[key]))
    for tau in (0.05, 0.1, 0.2, 0.3, 0.5):
        key = f"TL_tau{tau}"
        if key not in res: res[key] = run("TL", c["mode"], c["R"], c["L"], tau=tau); save()
        log(key, brief(res[key]), "fire", round(100 * statistics.mean(v["fire"] for v in res[key].values()), 1))
    for K in (8, 16, 32, 64, 128, 256, 512):
        key = f"TL_K{K}"
        if key not in res: res[key] = run("TL", c["mode"], c["R"], c["L"], budget=K); save()
        log(key, brief(res[key]))
    log("done")
