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
print("\n### Harm and end to end (T+L, R = L = 8)\n")
e2e = [k for k in cats if k != "templates"]
print("| model | arm | text KL | top-1 kept | (P)+c trained / frozen | " + " | ".join(e2e) + " |")
print("|---" * (len(e2e) + 5) + "|")
for d in rows:
    h = d["harm"]; fr = h.get("oracle_acc_frozen", h["oracle_acc_trained"])
    e = d.get("e2e", {})
    print(f"| {d['model']} | {d['arm']} | {h['text_kl']:.4f} | {pct(h['text_top1_kept'])} | {pct(h['oracle_acc_trained'])} / {pct(fr)} | "
          + " | ".join(pct(e[k]) if k in e else "" for k in e2e) + " |")
