"""Markdown tables from loopcpu/out/port_<model>.json (or loopcpu/results/).   python loopcpu/summarize_port.py FILE.json"""
import json, sys

d = json.load(open(sys.argv[1]))
B = ["literal", "implied", "mixed"]
pc = lambda x: f"{100 * x:.1f}"
ML, MR = d["main"]["L"], d["main"]["R"]
print(f"## {d['model']}: latent port on (a*b)+c mid (n = {d['n']} per bucket, same items)\n")
print(f"Read position: `)+`{'' if d['read_off'] == 0 else ' - 1'}; main config: write L = {ML}, read R = {MR} "
      f"(R picked by held-out probe accuracy on the fit split); tau = 0 unless stated.\n")
print("Examples: " + "; ".join(f"{bk}: `{d['examples'][bk][0]}`" for bk in B) + "\n")

print(f"### Accuracy (%) at L = {ML}, R = {MR}\n")
print("| arm | operand source | " + " | ".join(B) + " |\n|---|---|" + "---:|" * len(B))
rows = [("plain", "none (host alone)", lambda bk: d[f"plain_{bk}"]["acc"]),
        ("text oracle `(P)+c`", "answer in text", lambda bk: d["text_oracle"]["acc"]),
        ("T", "token reader only (shipped implant)", lambda bk: d[f"L{ML}_T_{bk}"]["acc"]),
        ("L", "latent port only", lambda bk: d[f"L{ML}_R{MR}_L_{bk}"]["acc"]),
        ("T+L", "token if literal, else port", lambda bk: d[f"L{ML}_R{MR}_TL_{bk}"]["acc"]),
        ("T+L-agree", "literal operands must agree with port", lambda bk: d[f"L{ML}_R{MR}_TLagree_{bk}"]["acc"]),
        ("L-mean", "mean value code where L fires", lambda bk: d[f"L{ML}_R{MR}_Lmean_{bk}"]["acc"]),
        ("L, query-only probe", "port, probe fitted at the query only", lambda bk: d[f"Lq_{bk}"]["acc"])]
for name, src, f in rows:
    print(f"| {name} | {src} | " + " | ".join(pc(f(bk)) for bk in B) + " |")
print("\nL-shuf (port digits permuted: a tens 1<->2, a units +3 mod 10, b +2 within 3..9): output = scrambled P' + c in "
      + ", ".join(f"{bk} {pc(d[f'L{ML}_R{MR}_Lshuf_{bk}']['follow'])}%" for bk in B)
      + "; the port fired (P' has 3 digits) on " + ", ".join(pc(d[f"L{ML}_R{MR}_Lshuf_{bk}"]["fire"]) + "%" for bk in B)
      + "; true answer " + ", ".join(pc(d[f"L{ML}_R{MR}_Lshuf_{bk}"]["acc"]) + "%" for bk in B) + ".")
print("Query fire rate / P correct at the query (%): " + "; ".join(
    f"{arm} " + ", ".join(f"{pc(d[f'L{ML}_R{MR}_{arm}_{bk}']['fire'])}/{pc(d[f'L{ML}_R{MR}_{arm}_{bk}']['P_correct'])}" for bk in B)
    for arm in ("L", "TL", "TLagree")) + ".\n")

print("### Probe accuracy (all three digits right, %), at the read position\n")
print("| R | " + " | ".join(f"{bk} query" for bk in B) + " | shots (fixed prefix) | query-only probe: implied query / shots |\n|---|" + "---:|" * (len(B) + 2))
for R in d["Rs"]:
    p = d["probe"][f"R{R}_off{d['read_off']}"]
    print(f"| {R} | " + " | ".join(pc(p[f"test_{bk}_query_all"]) for bk in B) + f" | {pc(p['test_literal_shots_all'])} | "
          f"{pc(p['qprobe_test_implied_query_all'])} / {pc(p['qprobe_test_literal_shots_all'])} |")

print("\n### Read layer R x write layer L: accuracy (%) of T+L / L on implied items\n")
Rs = d["Rs"]
print("| L \\ R | " + " | ".join(map(str, Rs)) + " | T |\n|---|" + "---:|" * (len(Rs) + 1))
for L in d["Ls"]:
    cells = [(f"{pc(d[f'L{L}_R{R}_TL_implied']['acc'])} / {pc(d[f'L{L}_R{R}_L_implied']['acc'])}" if f"L{L}_R{R}_TL_implied" in d else "")
             for R in Rs]
    print(f"| {L} | " + " | ".join(cells) + f" | {pc(d[f'L{L}_T_implied']['acc'])} |")

taus = sorted({float(k[3:].split('_')[0]) for k in d if k.startswith("tau")})
print(f"\n### Abstention threshold tau (L = {ML}, R = {MR}): accuracy / query fire rate (%), and near-miss writes\n")
print("| tau | " + " | ".join(f"L {bk}" for bk in B) + " | " + " | ".join(f"T+L {bk}" for bk in B)
      + " | `(d*ddd)+c` prompts written (L) |\n|---|" + "---:|" * (2 * len(B) + 1))
for t in taus:
    cells = [f"{pc(d[f'tau{t}_{a}_{bk}']['acc'])} / {pc(d[f'tau{t}_{a}_{bk}']['fire'])}" for a in ("L", "TL") for bk in B]
    sl = d["silent"].get(f"L_tau{t}", {}).get("(d*ddd)+c")
    print(f"| {t} | " + " | ".join(cells) + f" | {sl['prompts_with_a_write']}/{sl['n_prompts']} |" if sl else " |")

print("\n### Accuracy by tokens inside the parentheses (implied bucket, %)\n")
bi = d[f"L{ML}_R{MR}_TL_implied"]["by_inner"]; bp = d["plain_implied"]["by_inner"]
print("| inner tokens | n | plain | T+L |\n|---|---:|---:|---:|")
for k in bi: print(f"| {k} | {bi[k][0]} | {pc(bp[k][1])} | {pc(bi[k][1])} |")

print("\n### Checks\n")
cc = d["circuit_check"]
print(f"* compiled circuit vs Python mux reference: {sum(v['slot_mismatch'] for v in cc.values())} slot mismatches, "
      f"{sum(v['value_mismatch'] for v in cc.values())} value mismatches over {sum(v['slots_fired_ref'] for v in cc.values())} "
      f"reference slots (4 policies x 3 buckets, all spans incl. shots)")
rc = d["residual_check"]
print(f"* entering block L, positions not written are bit-identical: {all(v['nonslot_bit_equal'] for v in rc.values())} "
      f"(max |h| {max(v['max_abs_h'] for v in rc.values())}, big-M 1e6)")
for pol in ["T", "L_tau0.0", "TL_tau0.0"]:
    s = d["silent"][pol]
    print(f"* silent, {pol}: " + ", ".join(f"{k} {v['prompts_with_a_write']}/{v['n_prompts']} written, "
                                          f"logits bit-identical {v['logits_bit_identical_batches']}/{v['batches']} batches" for k, v in s.items()))
print(f"* circuit size (units / nnz): " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in d["circuit_units"].items()))
