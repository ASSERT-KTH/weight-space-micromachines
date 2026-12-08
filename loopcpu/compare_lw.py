"""Compare a re-run of the latent-write cells (default latent_write/out) with the shipped latent_write/results.

python loopcpu/compare_lw.py [new_dir]   -> one markdown table per cell: shipped / new / difference (points) per arm and layer,
plus the exactness checks (circuit mismatches, silent check, non-slot residual bit-equality) of the new run.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "latent_write", "out")
OLD = os.path.join(ROOT, "latent_write", "results")
pc = lambda x: 100 * x

worst = 0.0
for f in sorted(glob.glob(f"{NEW}/*.json")):
    name = os.path.basename(f)
    if not os.path.exists(os.path.join(OLD, name)):
        continue
    new, old = json.load(open(f)), json.load(open(os.path.join(OLD, name)))
    Ls = sorted(int(k[1:].split("_")[0]) for k in new if k.startswith("L") and k.endswith("_comp_true"))
    print(f"\n### {new['task']} {new['range']} {new['model']} (n={new['n']})\n")
    print("| arm | shipped | new | diff |\n|---|---:|---:|---:|")
    rows = [("plain", "plain", "acc"), ("text oracle", "text_oracle_true", "acc"), ("text tool line", "text_tool_line", "acc")]
    rows += [(f"L{l} compiled", f"L{l}_comp_true", "acc") for l in Ls]
    rows += [(f"L{l} corrupted: follow", f"L{l}_comp_corr", "follow") for l in Ls]
    rows += [(f"L{l} meanall", f"L{l}_comp_meanall", "acc") for l in Ls]
    for lab, k, m in rows:
        if k not in old:
            continue
        a, b = pc(old[k][m]), pc(new[k][m])
        if "corrupted" not in lab and "meanall" not in lab:
            worst = max(worst, abs(b - a))
        print(f"| {lab} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")
    cc = new["circuit_check_task"]
    sil = {k: v for k, v in new.items() if k.startswith("silent")}
    res = all(new[f"L{l}_residual_check"]["nonslot_bit_equal"] for l in Ls)
    print(f"\ncircuit mismatches pos/F/P: {cc['pos_mismatch']}/{cc['F_mismatch_positions']}/{cc['P_mismatch']}; "
          f"non-slot residual bit-equal at every L: {res}; silent: {json.dumps(sil)}")
print(f"\nlargest |diff| over accuracy rows (plain, oracle, tool line, compiled): {worst:.1f} points")
