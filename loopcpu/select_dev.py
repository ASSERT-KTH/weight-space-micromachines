"""Pick every configuration on the DEV sets, by a rule fixed before the dev sweep ran (2026-12-09), and print the test
commands. Nothing here reads a test file.

python loopcpu/select_dev.py [--dir loopcpu/out/sweep]  -> <dir>/selection.json + the sbatch lines for the test runs

Rule
  dev score = unweighted mean end-to-end accuracy over the 9 dev sets
              literal, words, heldout_num, wk_a, wk_b, ref_a, ref_b, comp_a, comp_b
  channels (run_channel.py): for each (model, arm, beta), the (R, L, write) with the highest dev score;
              ties: smaller R, then smaller L, then keep < fillmix < fillmix_sym.
              Headline per (model, arm): the beta with the highest dev score among those with text KL <= 0.05
              (the 2c level; threshold fixed before the sweep). Every beta is still scored on test, as a curve.
  frozen port (run_transfer.py, policy T+L): for each (model, probe in base / ref), the (R, L) grid cell with the
              highest dev score; same tie rule.
"""
import os, sys, json, glob, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(HERE, "out", "sweep"))
ap.add_argument("--kl_max", type=float, default=0.05)
args = ap.parse_args()
SETS = ["literal", "words", "heldout_num", "wk_a", "wk_b", "ref_a", "ref_b", "comp_a", "comp_b"]
WORDER = ["keep", "fillmix", "fillmix_sym"]


def mean(d): return sum(d[k]["acc"] if isinstance(d[k], dict) else d[k] for k in SETS) / len(SETS)


sel = {"rule": __doc__.split("Rule")[1].strip(), "channel": {}, "headline": {}, "transfer": {}}
cmds = []
for f in sorted(glob.glob(os.path.join(args.dir, "channel_*_dev.json"))):
    r = json.load(open(f))
    if "harm" not in r or not any(k.startswith("e2e_") for k in r): continue
    a = r["args"]; key = (r["model"], r["arm"], a["beta"] if r["arm"] != "newdim" else 0.0)
    for k, v in r.items():
        if not k.startswith("e2e_") or not all(s in v for s in SETS): continue
        w, L = k[4:].rsplit("_L", 1)
        cand = (-mean(v), a["R"], int(L), WORDER.index(w))
        row = {"model": r["model"], "arm": r["arm"], "beta": a["beta"], "R": a["R"], "L": int(L), "write": w,
               "dev_score": mean(v), "text_kl": r["harm"]["text_kl"], "dev": v}
        if key not in sel["channel"] or cand < sel["channel"][key]["_c"]: sel["channel"][key] = {**row, "_c": cand}
for key, row in sel["channel"].items():
    m, arm, _ = key; h = sel["headline"].get((m, arm))
    if row["text_kl"] <= args.kl_max and (h is None or row["dev_score"] > h["dev_score"]): sel["headline"][m, arm] = row
    model = {"Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base", "Qwen3-1.7B-Base": "Qwen/Qwen3-1.7B-Base"}[m]
    cmds.append(f"LW_CAP_GB=80 LW_MODEL={model} LC_OUT={args.dir} sbatch -J test-{arm}-R{row['R']}-b{row['beta']:g}-{m[6:10]} "
                f"loopcpu/jobs/run.sbatch python loopcpu/run_channel.py --arm {arm} --R {row['R']} --beta {row['beta']:g} "
                f"--Ls {row['L']} --writes {row['write']} --split test --load")

for f in sorted(glob.glob(os.path.join(args.dir, "transfer_*_dev.json"))):
    r = json.load(open(f))
    for pn in ("base", "ref"):
        best = None
        for R, L in r["grid"]:
            ks = [f"{s}_R{R}_L{L}_{pn}_TL" for s in SETS]
            if not all(k in r for k in ks): continue
            sc = sum(r[k]["acc"] for k in ks) / len(SETS); c = (-sc, R, L)
            if best is None or c < best[0]: best = (c, R, L, sc)
        if best: sel["transfer"][r["model"], pn] = {"R": best[1], "L": best[2], "dev_score": best[3]}
for m in {m for m, _ in sel["transfer"]}:
    cells = sorted({(v["R"], v["L"]) for (mm, _), v in sel["transfer"].items() if mm == m})
    model = {"Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base", "Qwen3-1.7B-Base": "Qwen/Qwen3-1.7B-Base"}[m]
    cmds.append(f"LW_CAP_GB=80 LW_MODEL={model} LC_OUT={args.dir} sbatch -J test-transfer-{m[6:10]} -t 02:00:00 loopcpu/jobs/run.sbatch "
                f"python loopcpu/run_transfer.py --split test --Rs {','.join(sorted({str(R) for R, _ in cells}))} "
                f"--grid {','.join(f'{R}:{L}' for R, L in cells)}")

out = {"rule": sel["rule"], "kl_max": args.kl_max,
       "channel": [{k: v for k, v in row.items() if k != "_c"} for row in sel["channel"].values()],
       "headline": [{k: v for k, v in row.items() if k != "_c"} for row in sel["headline"].values()],
       "transfer": [{"model": m, "probe": p, **v} for (m, p), v in sel["transfer"].items()], "test_commands": cmds}
json.dump(out, open(os.path.join(args.dir, "selection.json"), "w"), indent=1)
for row in out["channel"]:
    print(f"{row['model']:16s} {row['arm']:12s} beta {row['beta']:<4g} -> R{row['R']} L{row['L']} {row['write']:12s} "
          f"dev {row['dev_score']*100:5.1f}  KL {row['text_kl']:.4f}")
for row in out["headline"]: print("headline", row["model"], row["arm"], "beta", row["beta"])
for row in out["transfer"]: print("transfer", row)
print("\n".join(cmds))
