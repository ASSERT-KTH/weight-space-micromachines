"""Step 4 tables -> loopcpu/results/step4.md (reads $LC_OUT or loopcpu/out/step4).

python loopcpu/summarize4.py [--split dev|test]
"""
import os, sys, json, glob, random, statistics, argparse

HERE = os.path.dirname(os.path.abspath(__file__))



class T4:                      # tasks4's set names and buckets, without importing torch (login node)
    SOURCES = ("lit", "words", "wk", "ref", "comp")
    @staticmethod
    def set_names(): return [f"{f}_{s}" for f in ("mul", "sum", "fib", "gcd") for s in T4.SOURCES]
    @staticmethod
    def bucket(name):
        f, s = name.split("_")
        return "literal" if s == "lit" else "implied" if s == "words" or f in ("sum", "fib") else "mixed"

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); args = ap.parse_args()
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out", "step4"))
MODELS = ["Qwen3-0.6B-Base", "Qwen3-1.7B-Base"]
NAMES = T4.set_names()
BUCKETS = {b: [k for k in NAMES if T4.bucket(k) == b] for b in ("literal", "implied", "mixed")}
pc = lambda x: "-" if x is None else f"{100 * x:.1f}"


def J(stage, tag, mode=None):
    f = os.path.join(OUTD, f"step4_{stage}_{tag}_{args.split}{'_' + mode if mode else ''}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def arm_sets(d, prefix):
    """{set: summary} for base-arm keys '<set>_<arm>'."""
    return {k: d[f"{k}_{prefix}"] for k in NAMES if f"{k}_{prefix}" in d}


def mean_acc(r, keys=None):
    ks = [k for k in (keys or NAMES) if k in r]
    return statistics.mean(r[k]["acc"] for k in ks) if ks else None


def boot(a, b, n=10000, seed=0):
    """Paired bootstrap over items: mean(a) - mean(b), 95% interval. a, b: bit strings over the same items."""
    x = [int(u) - int(v) for u, v in zip(a, b)]; r = random.Random(seed); N = len(x)
    ds = sorted(sum(x[r.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(x) / N, ds[int(0.025 * n)], ds[int(0.975 * n)]


L = [f"# Step 4 results ({args.split})", ""]
for tag in MODELS:
    base, fin = J("base", tag), J("final", tag)
    grids = {m: J("grid", tag, m) for m in ("single", "two")}
    sel = fin.get("selection", {}).get("policies")
    if not sel and os.path.exists(os.path.join(HERE, "results", "step4_selection.json")):
        sel = json.load(open(os.path.join(HERE, "results", "step4_selection.json"))).get(tag, {}).get("policies")
    src = {**grids["single"], **grids["two"], **fin}
    arms = {}
    for a in ("plain", "oracle", "textproxy", "tool", "fixed"):
        r = arm_sets(base, a)
        if r: arms[a] = r
    if sel:
        for pol, c in sel.items():
            key = f"T_L{c['L']}" if pol == "T" and f"T_L{c['L']}" in src else f"{pol}_{c['mode']}_R{c['R']}_L{c['L']}"
            if key in src: arms[f"{pol} ({c['mode']} R{c['R']} L{c['L']})"] = src[key]
    if not arms: continue
    L += [f"## {tag}", "", "Exact-answer accuracy (%), n = 200 per set. Implant arms at the dev-selected configs.", ""]
    hdr = list(arms)
    L += ["| set | bucket | " + " | ".join(hdr) + " |", "|---|---|" + "---|" * len(hdr)]
    for k in NAMES:
        L.append(f"| {k} | {T4.bucket(k)} | " + " | ".join(pc(arms[a][k]["acc"]) if k in arms[a] else "-" for a in hdr) + " |")
    for b, ks in BUCKETS.items():
        L.append(f"| **{b}** (mean) | | " + " | ".join(pc(mean_acc(arms[a], ks)) for a in hdr) + " |")
    L.append("| **all 20** (mean) | | " + " | ".join(pc(mean_acc(arms[a])) for a in hdr) + " |")
    L.append("")
    tl = [a for a in hdr if a.startswith("TL (")]
    if tl:
        r = arms[tl[0]]
        L += [f"TL pick, per set: fire rate / loaded-value accuracy / CPU result correct / answer follows the loaded value "
              f"/ follows a wrong loaded value (n wrong) / steps min-med-max", "",
              "| set | fire | loaded ok | P ok | follow | follow wrong (n) | steps |", "|---|---|---|---|---|---|---|"]
        for k in NAMES:
            v = r[k]
            L.append(f"| {k} | {pc(v['fire'])} | {pc(v['loaded_ok'])} | {pc(v['P_ok'])} | {pc(v.get('follow'))} | "
                     f"{pc(v.get('follow_wrongP'))} ({v.get('n_wrongP', '-')}) | {v['steps']} |")
        L.append("")
    # controls / curves
    if fin:
        rows = [(k, fin[k]) for k in fin if k.startswith("TL_ctrl_") or k.startswith("TL_tau") or k.startswith("TL_K")]
        if rows:
            L += ["Controls and curves at the TL pick (mean over 20 sets; fire = query span loaded):", "",
                  "| run | all | literal | implied | mixed | fire | follow |", "|---|---|---|---|---|---|---|"]
            for k, r in rows:
                L.append(f"| {k} | {pc(mean_acc(r))} | " + " | ".join(pc(mean_acc(r, ks)) for ks in BUCKETS.values()) +
                         f" | {pc(statistics.mean(v['fire'] for v in r.values()))} | {pc(statistics.mean(v.get('follow', 0) for v in r.values()))} |")
            L.append("")
    # probes
    pj = J("probe", tag)
    if pj:
        L += ["Probe: operand value read exactly (all needed digits), by source (mean over families), per read mode and R:", "",
              "| probe | lit | words | wk | ref | comp |", "|---|---|---|---|---|---|"]
        for k in sorted(k for k in pj if k.startswith("probe_")):
            L.append(f"| {k[6:]} | " + " | ".join(pc(statistics.mean(pj[k][f'{f}_{s}']['value_acc'] for f in ('mul', 'sum', 'fib', 'gcd')))
                                                for s in T4.SOURCES) + " |")
        L.append("")
    # cost
    cost = {}
    for a in hdr:
        v = [arms[a][k].get("s_per_item") for k in NAMES if k in arms[a] and arms[a][k].get("s_per_item")]
        if v: cost[a] = statistics.mean(v)
    if cost:
        L += ["Wall clock, seconds per item (batch 50, 8 new tokens; GH200): " + ", ".join(f"{a} {v:.4f}" for a, v in cost.items())]
        if "tool" in arms:
            L.append(f"Python-tool arm: {statistics.mean(arms['tool'][k]['gen_tokens_mean'] for k in NAMES):.1f} generated "
                     f"tokens per item for the code line (24 max), invalid code {pc(statistics.mean(arms['tool'][k]['invalid'] for k in NAMES))}%.")
        L.append("")
    # paired bootstraps (TL pick vs base arms)
    if tl:
        L += ["Paired bootstrap over all 4000 items (10k resamples), TL pick minus arm, points [95% interval]:", ""]
        a_bits = "".join(arms[tl[0]][k]["ok"] for k in NAMES)
        for b in ("plain", "tool", "textproxy", "oracle"):
            if b in arms and all(k in arms[b] for k in NAMES):
                d, lo, hi = boot(a_bits, "".join(arms[b][k]["ok"] for k in NAMES))
                L.append(f"- vs {b}: {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        L.append("")
out = os.path.join(HERE, "results", f"step4_{args.split}.md")
open(out, "w").write("\n".join(L)); print("\n".join(L)); print("->", out)
