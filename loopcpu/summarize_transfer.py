"""Markdown tables from out/transfer_<model>.json and out/dark_<model>.json.

python loopcpu/summarize_transfer.py loopcpu/out/transfer_X.json [loopcpu/out/dark_X.json]
"""
import sys, json

pct = lambda x: f"{100 * x:.1f}"


def transfer(d):
    cats = list(d["examples"]); e2e = [k for k in cats if k != "templates"]
    print(f"## Transfer test, {d['model']} (read_off {d['read_off']}, kmax {d['kmax']})\n")
    print("Examples:\n"); [print(f"- `{k}`: {v}") for k, v in d["examples"].items()]
    wrong = {ph: vg for ph, vg in d["fact_check"].items() if vg[0] != vg[1]}
    print(f"\nHost answers {len(d['fact_check']) - len(wrong)}/{len(d['fact_check'])} facts directly; wrong: {wrong}\n")
    for pos, key in (("operand position (token before `)+`)", "probe"), ("last prompt token", "probe_last_token")):
        if key not in d: continue
        print(f"### Probe read accuracy (all 3 digits), {pos}: base / ref\n")
        print("| R | " + " | ".join(cats) + " |"); print("|---" * (len(cats) + 1) + "|")
        for name, st in d[key].items():
            if key == "probe" and not name.endswith(f"off{d['read_off']}"): continue
            print(f"| {name.split('_')[0]} | " + " | ".join(f"{pct(st['base_' + k])} / {pct(st['ref_' + k])}" for k in cats) + " |")
        print()
    print("### End to end (exact answer), T+L arm: base / ref probe\n")
    cols = ["plain", "oracle", "resolved_T"] + [f"R{R}_L{L}" for R, L in d["grid"]]
    print("| set | " + " | ".join(cols) + " |"); print("|---" * (len(cols) + 1) + "|")
    for k in e2e:
        row = [pct(d[f"{k}_{c}"]["acc"]) for c in cols[:3]]
        row += [f"{pct(d[f'{k}_R{R}_L{L}_base_TL']['acc'])} / {pct(d[f'{k}_R{R}_L{L}_ref_TL']['acc'])}" for R, L in d["grid"]]
        print(f"| {k} | " + " | ".join(row) + " |")
    print()


def dark(d):
    print(f"## Quiet-subspace probe, {d['model']} (write entering block {d['rw']}, k = {d['k']})\n")
    print("Read-gain eigenvalue / median at quantiles:", {k: round(v, 3) for k, v in d["read_gain_spectrum"].items()}, "\n")
    print("| subspace | read gain vs avg dir | natural var vs avg dir |"); print("|---|---|---|")
    for n, s in d["subspaces"].items(): print(f"| {n} | {s['read_gain_vs_avg_dir']:.3f} | {s['natural_var_vs_avg_dir']:.3f} |")
    reads = d["reads"]
    print(f"\n| subspace | alpha | KL answer | top-1 same | KL text (1 pos) | KL text (every pos) | top-1 same (every pos) | "
          + " | ".join(f"decode @{r}" for r in reads) + " |")
    print("|---" * (7 + len(reads)) + "|")
    for key, st in d["inject"].items():
        n, a = key.rsplit("_", 1); t = st.get("task", st)
        if a == "none":
            print(f"| {n} | none | | | | | | " + " | ".join(pct(t["decode_all_digits"][str(r)]) for r in reads) + " |"); continue
        tx, te = st["text"], st.get("text_every_pos", {"kl": float("nan"), "top1_same": float("nan")})
        print(f"| {n} | {a[1:]} | {t['kl']:.4f} | {pct(t['top1_same'])} | {tx['kl']:.4f} | {te['kl']:.4f} | {pct(te['top1_same'])} | "
              + " | ".join(pct(t["decode_all_digits"][str(r)]) for r in reads) + " |")
    print()


for p in sys.argv[1:]:
    d = json.load(open(p))
    (dark if "inject" in d else transfer)(d)
