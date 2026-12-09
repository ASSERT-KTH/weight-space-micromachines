"""Step 3c: token-oracle end to end -- token reader -> looping CPU -> variable-width writer, on four task families.

python loopcpu/run_cpu_e2e.py [--Ls 8] [--n 300] [--budget 1024]   -> $LC_OUT/cpu_e2e_<model>.json

Arms per family (same items, one few-shot prefix with one shot per family):
  plain       the host alone on the task prompt
  oracle      the host on `What is (P)+c?` (the pass bar, as latent_write)
  textproxy   the host on the exact text the write stands for (` ( the .. (P)+c` or ` (P)+c`)
  cpu         the implant: compiled reader -> CPU loop (budget steps, timeout = silent) -> writer bank at L
Also: CPU step counts per item, timeouts, and the silence check (prompts with no pattern: logits bit-identical).
"""
import os, sys, json, time, argparse, statistics
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from lwv1 import load, parse_int, DEV
import progreader as pr
from vwriter import fit_vbank
from cpuimplant import CPUImplant

ap = argparse.ArgumentParser()
ap.add_argument("--Ls", default="8"); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--budget", type=int, default=1024); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
LS = [int(x) for x in args.Ls.split(",")]
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out")); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, f"cpu_e2e_{TAG}.json")
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
torch.manual_seed(0)
tok, model = load()
res = {"model": TAG, "args": vars(args), "prefix": pr.PREFIX}
save = lambda: json.dump(res, open(OUT, "w"), indent=1)

ITEMS = {f: pr.cpu_items(f, args.n, args.seed) for f in pr.FAMS}
P = {f: [pr.PREFIX + f"Q: {q}\nA: " for x, y, c, q, Pv in v] for f, v in ITEMS.items()}
ANS = {f: [Pv + c for x, y, c, q, Pv in v] for f, v in ITEMS.items()}
toks = lambda p: [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
for f in pr.FAMS:                                             # the reader's reference parse finds the query span
    for p, (x, y, c, q, Pv) in zip(P[f][:100], ITEMS[f][:100]):
        t = toks(p); calls = pr.ref_parse(t); cp = max(calls)
        assert calls[cp][:3] == (f, x, y), (t[-15:], calls[cp])
res["examples"] = {f: ITEMS[f][0][3] for f in pr.FAMS}
log("examples", res["examples"])


@torch.no_grad()
def gen(prompts, imp=None, L=None, bs=50):
    outs = []
    for i in range(0, len(prompts), bs):
        e = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        if imp is not None: imp.reset(); imp.attach(model, L)
        try:
            g = model.generate(**e, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            if imp is not None: imp.detach_()
        outs += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


def acc(f, outs): return sum(parse_int(o) == y for o, y in zip(outs, ANS[f])) / len(outs)


for f in pr.FAMS:
    res[f"{f}_plain"] = acc(f, gen(P[f]))
    res[f"{f}_oracle"] = acc(f, gen([pr.PREFIX + f"Q: What is ({Pv})+{c}?\nA: " for x, y, c, q, Pv in ITEMS[f]]))
    m_of = lambda x, y: len(toks(f" ({pr.inner_text(f, x, y)})+")) - 2
    res[f"{f}_textproxy"] = acc(f, gen([pr.PREFIX + f"Q: What is ({pr.oracle_inner(Pv, m_of(x, y))})+{c}?\nA: "
                                        for x, y, c, q, Pv in ITEMS[f]]))
    log(f, "plain", round(res[f"{f}_plain"] * 100, 1), "oracle", round(res[f"{f}_oracle"] * 100, 1),
        "textproxy", round(res[f"{f}_textproxy"] * 100, 1)); save()

ENC = fit_vbank(LS)
D = model.config.hidden_size
for L in LS:
    imp = CPUImplant(model, tok, {L: ENC[L].reshape(-1, D)}, budget=args.budget)
    for f in pr.FAMS:
        steps_q, n_fire, n_to = [], 0, 0
        outs = []
        for i in range(0, len(P[f]), 50):
            ps = P[f][i:i + 50]
            e = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            imp.reset(); imp.attach(model, L)
            try:
                g = model.generate(**e, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            finally:
                imp.detach_()
            outs += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
            C = imp.calls; T = e.input_ids.shape[1]
            qcp = T - (len(toks(f")+{ITEMS[f][0][2]}?\nA: ")))       # the query's `)+` (suffix length is constant)
            qc = C[C[:, 1] == qcp]
            steps_q += qc[:, 4].tolist(); n_fire += len(qc); n_to += int((qc[:, 3] < 0).sum())
            assert imp.maxabs < 1e5
        res[f"{f}_cpu_L{L}"] = acc(f, outs)
        res[f"{f}_steps_L{L}"] = {"n_query_calls": n_fire, "timeouts": n_to, "min": min(steps_q), "median": statistics.median(steps_q),
                                  "max": max(steps_q)}
        log(f"L{L}", f, "cpu", round(res[f"{f}_cpu_L{L}"] * 100, 1), res[f"{f}_steps_L{L}"]); save()

    # silence: prompts with no pattern (free text, near misses) -> logits bit-identical to the plain host
    txt = [t for t in open(os.path.join(ROOT, "latent_write", "silent_text.txt")).read().split("\n\n") if len(t) > 40][:40]
    near = [pr.PREFIX.replace("Q: What is (17*6)", "Q: What is (17 * 6)").replace("(fib 11)", "(fib eleven)")
            .replace("(sum 1 to 9)", "(sum 1 to nine)").replace("(gcd 48 18)", "(gcd 48, 18)") + "Q: What is (fib x)+3?\nA: "]
    same = []
    for ps in [txt[i:i + 10] for i in range(0, len(txt), 10)] + [near]:
        e = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        with torch.no_grad():
            a = model(**e).logits
            imp.reset(); imp.attach(model, L)
            try: b = model(**e).logits
            finally: imp.detach_()
        same.append(bool(torch.equal(a, b)) and len(imp.calls) == 0)
    res[f"silent_bit_identical_L{L}"] = same
    log(f"L{L} silent bit-identical", same); save()
log("done")
