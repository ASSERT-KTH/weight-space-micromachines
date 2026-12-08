"""Writer bank for the fill write (hreader nslot > 4): every token inside the parentheses is written.

The write makes a span of n inner tokens read, to the host, like the text  ` (` + filler * (n - 4) + ` (` + P + `)+c`:
the last 4 slots are the shipped " (" and the 3 digits of P, the slots before them a filler token that the host
ignores (chosen with textproxy.py). Per slot c (tokens before `)+`), ridge [1, digits of P] -> residual entering
block L, fitted on such text prompts (frozen host) with m = n - 4 drawn uniformly from 0..nslot - 4; slot c uses the
prompts whose span reaches it. Rows ordered as the circuit's slots: i = 1..nslot <-> c = nslot + 1 - i.
"""
import random
import torch
from lwv1 import load, collect, ridge, digit_feats


def fill_prompts(S, nslot, filler, n_fit, seed):
    r = random.Random(seed); out = []
    for k in range(n_fit):
        m = r.randint(0, nslot - 4); V = r.randint(100, 999); c = r.choice([c for *_, c in S["test"]])
        out.append((S["prefix"] + f"Q: What is ({filler * m} ({V})+{c}?\nA: ", m, V))
    return out


def fit_fill_bank(S, layers, nslot, filler, n_fit=4000, seed=5):
    tok, _ = load()
    items = fill_prompts(S, nslot, filler, n_fit, seed)
    for p, m, V in items[:50]:                                                     # every filler is one token
        t = [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
        cp = max(j for j, x in enumerate(t) if x == ")+")
        assert t[cp - 4] == " (" and all(x == filler for x in t[cp - 4 - m:cp - 4]), (t[cp - 6 - m:cp + 1], filler)
    t0 = [tok.decode([i]) for i in tok(items[0][0], add_special_tokens=False).input_ids]
    cp_fe = len(t0) - max(j for j, x in enumerate(t0) if x == ")+")              # `)+` offset from the end (constant)
    FE = [cp_fe + (nslot + 1 - i) for i in range(1, nslot + 1)]
    H = collect([p for p, _, _ in items], layers, FE)
    Fo = torch.cat([torch.ones(len(items), 1), digit_feats([V for _, _, V in items], 3)], 1)
    span = torch.tensor([m + 4 for _, m, _ in items])
    ENC = {}
    for l in layers:
        rows = []
        for i in range(1, nslot + 1):
            c = nslot + 1 - i; keep = span >= c
            rows.append(ridge(Fo[keep], H[l][keep, i - 1]))
        ENC[l] = torch.stack(rows).cpu()                                           # [nslot, 31, D]
    return ENC
