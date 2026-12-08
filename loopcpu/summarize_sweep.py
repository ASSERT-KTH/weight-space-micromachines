"""Tables for the step-2e dev sweep (and, once run, the test scores of the dev-selected configurations).

python loopcpu/summarize_sweep.py [--dir loopcpu/out/sweep]  -> stdout markdown (copy into results/sweep.md)
"""
import os, json, glob, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(HERE, "out", "sweep")); args = ap.parse_args()
SETS = ["literal", "words", "heldout_num", "wk_a", "wk_b", "ref_a", "ref_b", "comp_a", "comp_b"]
pct = lambda x: f"{100 * x:.1f}"
acc = lambda v: v["acc"] if isinstance(v, dict) else v

rows = []
for f in sorted(glob.glob(os.path.join(args.dir, "channel_*_dev.json"))):
    r = json.load(open(f))
    if "harm" not in r: continue
    for k, v in r.items():
        if k.startswith("e2e_") and all(s in v for s in SETS):
            w, L = k[4:].rsplit("_L", 1)
            rows.append((r["model"], r["arm"], r["args"]["beta"], r["args"]["R"], int(L), w,
                         sum(acc(v[s]) for s in SETS) / len(SETS), r["harm"]["text_kl"], v))

print("## Dev sweep: dev score (mean of 9 sets) per configuration\n")
for m in sorted({x[0] for x in rows}):
    print(f"### {m}\n\n| arm | beta | R | text KL | " + " | ".join(f"L{L} {w}" for L in (4, 8, 12) for w in ("keep", "fillmix", "fillmix_sym")) + " |")
    print("|---|---|---|---|" + "---|" * 9)
    keys = sorted({(x[1], x[2], x[3]) for x in rows if x[0] == m})
    for arm, b, R in keys:
        cell = {(x[4], x[5]): x[6] for x in rows if x[:4] == (m, arm, b, R)}
        kl = next(x[7] for x in rows if x[:4] == (m, arm, b, R))
        print(f"| {arm} | {b:g} | {R} | {kl:.4f} | " + " | ".join(pct(cell[L, w]) if (L, w) in cell else "" for L in (4, 8, 12)
                                                         for w in ("keep", "fillmix", "fillmix_sym")) + " |")
    print()

sp = os.path.join(args.dir, "selection.json")
if os.path.exists(sp):
    sel = json.load(open(sp))
    print("## Selected on dev, scored on test\n")
    print("| model | arm | beta | R | L | write | text KL | dev score | test score | " + " | ".join(SETS) + " |")
    print("|---|---|---|---|---|---|---|---|---|" + "---|" * len(SETS))
    for row in sorted(sel["channel"], key=lambda x: (x["model"], x["arm"], x["beta"])):
        f = os.path.join(args.dir, f"channel_{row['arm']}_R{row['R']}_b{row['beta']:g}_{row['model']}_test.json")
        t = json.load(open(f)).get(f"e2e_{row['write']}_L{row['L']}") if os.path.exists(f) else None
        ts = pct(sum(t[s] for s in SETS) / len(SETS)) if t else "-"
        hl = any(h["model"] == row["model"] and h["arm"] == row["arm"] and h["beta"] == row["beta"] for h in sel["headline"])
        print(f"| {row['model']} | {row['arm']}{' *' if hl else ''} | {row['beta']:g} | {row['R']} | {row['L']} | {row['write']} | "
              f"{row['text_kl']:.4f} | {pct(row['dev_score'])} | {ts} | " +
              " | ".join(f"{pct(row['dev'][s])} / {pct(t[s])}" if t else pct(row["dev"][s]) for s in SETS) + " |")
    print("\n(* = headline beta for the arm: best dev score with text KL <= %g; cells: dev / test)\n" % sel["kl_max"])
    for tr in sel["transfer"]:
        f = os.path.join(args.dir, f"transfer_{tr['model']}_test.json")
        if not os.path.exists(f): continue
        t = json.load(open(f)); R, L, pn = tr["R"], tr["L"], tr["probe"]
        vals = {s: acc(t[f"{s}_R{R}_L{L}_{pn}_TL"]) for s in SETS if f"{s}_R{R}_L{L}_{pn}_TL" in t}
        print(f"frozen port {tr['model']} probe {pn} R{R} L{L}: dev {pct(tr['dev_score'])}, test " +
              ", ".join(f"{s} {pct(v)}" for s, v in vals.items()) +
              f"; plain / oracle on test: " + ", ".join(f"{s} {pct(acc(t[s + '_plain']))}/{pct(acc(t[s + '_oracle']))}" for s in SETS if s + "_plain" in t))
