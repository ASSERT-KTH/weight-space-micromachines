"""Markdown table over out/channel_<arm>_R<R>_<model>.json files.

python loopcpu/summarize_channel.py loopcpu/out/channel_*.json
"""
import sys, json

pct = lambda x: f"{100 * x:.1f}"
rows = [json.load(open(p)) for p in sys.argv[1:]]
rows.sort(key=lambda d: (d["model"], ["newdim", "newdim_lora", "quiet_lora", "random_lora"].index(d["arm"])))
cats = ["words", "heldout_num", "templates", "wk_a", "wk_b", "ref_a", "ref_b", "comp_a", "comp_b"]
print("### Read accuracy at the operand token, held-out test sets (all 3 digits)\n")
print("| model | arm | params | val | " + " | ".join(cats) + " |"); print("|---" * (len(cats) + 4) + "|")
for d in rows:
    v = d.get(f"val_acc_ep{d['args']['epochs'] - 1}", float("nan"))
    print(f"| {d['model']} | {d['arm']} | {d['n_params'] / 1e6:.2f}M | {pct(v)} | " + " | ".join(pct(d["read"][k]) for k in cats) + " |")
print("\n### Harm\n")
print("| model | arm | text KL | top-1 kept | (P)+c trained / frozen |"); print("|---|---|---|---|---|")
for d in rows:
    h = d["harm"]; fr = h.get("oracle_acc_frozen", h["oracle_acc_trained"])
    print(f"| {d['model']} | {d['arm']} | {h['text_kl']:.4f} | {pct(h['text_top1_kept'])} | {pct(h['oracle_acc_trained'])} / {pct(fr)} |")
e2e = ["literal"] + [k for k in cats if k != "templates"]
print("\n### End to end (T+L, R = L = 8): 4-slot write / fill all inner tokens / fill only digits and `*` (shipped bank on the last 4 slots, fill bank on the rest)\n")
print("| model | arm | " + " | ".join(e2e) + " |"); print("|---" * (len(e2e) + 2) + "|")
for d in rows:
    W = [d.get("e2e_keep", d.get("e2e", {})), d.get("e2e_fillmix", {}), d.get("e2e_fillmix_sym", {})]
    cell = lambda k: " / ".join(pct(w[k]) if k in w else "-" for w in W)
    print(f"| {d['model']} | {d['arm']} | " + " | ".join(cell(k) for k in e2e) + " |")
