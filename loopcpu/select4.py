"""Step 4 selection rule (fixed 2026-12-09, before any step-4 implant result was seen):

  dev score = unweighted mean exact-answer accuracy over the 20 dev sets (4 families x 5 operand sources, n = 200 each)
  T (token reader only): the write layer L with the highest dev score.
  L, TL, TLagree: the (read mode, R, L) with the highest dev score over the grid
      single: R in {4, 8, 12, ...} with R <= L;  two: R in {4, 8, ..., 24};  L in {4, 8, 12}.
  ties: single before two (no second prefill), then smaller R, then smaller L.
  Headline arm: TL. Controls (corrupt / mean / shuffle), the abstention curve and the fixed-K curve run at the TL pick.
  Test: scored once, at these picks, with the base arms (plain, text oracle, text the write stands for, Python tool,
  fixed-function implant).

python loopcpu/select4.py   (reads $LC_OUT or loopcpu/out/step4) -> loopcpu/results/step4_selection.json
"""
import os, json, glob, statistics, re

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.environ.get("LC_OUT", os.path.join(HERE, "out", "step4"))
sel = {}
for f in sorted(glob.glob(os.path.join(OUTD, "step4_grid_*_dev_*.json"))):
    d = json.load(open(f)); tag = d["model"]
    S = sel.setdefault(tag, {"cands": []})
    for k, v in d.items():
        m = re.fullmatch(r"(T)_L(\d+)", k) or re.fullmatch(r"(L|TL|TLagree)_(single|two)_R(\d+)_L(\d+)", k)
        if not m: continue
        score = statistics.mean(x["acc"] for x in v.values())
        if m.group(1) == "T": c = dict(policy="T", mode="single", R=int(m.group(2)), L=int(m.group(2)))
        else: c = dict(policy=m.group(1), mode=m.group(2), R=int(m.group(3)), L=int(m.group(4)))
        c["dev_score"] = score; S["cands"].append(c)
out = {}
for tag, S in sel.items():
    pick = {}
    for pol in ("T", "L", "TL", "TLagree"):
        cs = [c for c in S["cands"] if c["policy"] == pol]
        if not cs: continue
        best = max(c["dev_score"] for c in cs)
        cs = sorted([c for c in cs if c["dev_score"] == best], key=lambda c: (c["mode"] != "single", c["R"], c["L"]))
        pick[pol] = cs[0]
    out[tag] = {"policies": pick, "n_candidates": len(S["cands"])}
    print(tag, {p: (c["mode"], c["R"], c["L"], round(100 * c["dev_score"], 1)) for p, c in pick.items()})
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({**out, "rule": __doc__}, open(os.path.join(HERE, "results", "step4_selection.json"), "w"), indent=1)
